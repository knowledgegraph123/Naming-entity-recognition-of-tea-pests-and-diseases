import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_pretrained_bert import BertModel, BertTokenizer, BertLayerNorm
import math
from typing import Optional, Tuple


class LearnableRelativePositionBias(nn.Module):
    """【创新1】可学习的相对位置偏置矩阵"""

    def __init__(self, max_seq_len=512, num_heads=12):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads
        # 相对位置偏置矩阵 (2*max_seq_len-1, num_heads)
        self.relative_position_bias = nn.Parameter(
            torch.zeros(2 * max_seq_len - 1, num_heads)
        )
        # 相对位置索引预计算
        self.register_buffer("relative_position_index", self._compute_relative_position_index())

    def _compute_relative_position_index(self):
        """计算相对位置索引矩阵"""
        distance = torch.arange(1 - self.max_seq_len, self.max_seq_len)
        # 映射到 [0, 2*max_seq_len-2]
        relative_position_index = distance + self.max_seq_len - 1
        return relative_position_index

    def get_bias(self, seq_len):
        """获取指定序列长度的偏置矩阵"""
        # 获取需要的偏置值
        bias = self.relative_position_bias[self.relative_position_index[:seq_len, :seq_len].reshape(-1)]
        bias = bias.reshape(seq_len, seq_len, self.num_heads)
        # 转置为 (num_heads, seq_len, seq_len)
        bias = bias.permute(2, 0, 1).contiguous()
        return bias.unsqueeze(0)  # (1, num_heads, seq_len, seq_len)


class CrossLayerHierarchicalMask(nn.Module):
    """【创新2】跨层分层掩码矩阵 - 处理嵌套实体结构"""

    def __init__(self, num_layers=12):
        super().__init__()
        self.num_layers = num_layers
        # 每层的掩码强度系数 (可学习)
        self.mask_strength = nn.Parameter(torch.ones(num_layers) * 0.5)

    def forward(self, attention_mask: torch.Tensor, layer_idx: int,
                entity_boundaries: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            attention_mask: (batch, seq_len) 原始padding mask
            layer_idx: 当前层索引
            entity_boundaries: (batch, seq_len, seq_len) 实体边界矩阵，1表示在同一个实体内部
        Returns:
            hierarchical_mask: (batch, 1, seq_len, seq_len) 分层掩码
        """
        batch_size, seq_len = attention_mask.shape

        # 基础padding掩码
        base_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
        base_mask = base_mask * base_mask.transpose(-1, -2)  # (batch, 1, seq_len, seq_len)

        if entity_boundaries is None:
            return base_mask

        # 分层掩码: 浅层关注局部(实体内部)，深层关注全局
        depth_factor = layer_idx / self.num_layers  # 0->1, 越深越关注外部

        # 实体内部保留权重高，外部权重低
        inner_strength = 1.0 - depth_factor * self.mask_strength[layer_idx]
        outer_strength = depth_factor * self.mask_strength[layer_idx]

        hierarchical_mask = inner_strength * entity_boundaries + outer_strength * (1 - entity_boundaries)
        hierarchical_mask = hierarchical_mask.unsqueeze(1)  # (batch, 1, seq_len, seq_len)

        # 结合padding掩码
        return base_mask * hierarchical_mask


class HeterogeneousMultiHeadAttention(nn.Module):
    """【创新3】异构多头注意力机制 - 局部头+全局头分工"""

    def __init__(self, hidden_size, num_heads, attention_probs_dropout_prob=0.1,
                 local_ratio=0.5, local_window=3):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_size = hidden_size // num_heads
        self.local_ratio = local_ratio
        self.num_local_heads = int(num_heads * local_ratio)
        self.num_global_heads = num_heads - self.num_local_heads
        self.local_window = local_window

        assert self.head_size * num_heads == hidden_size

        # Q,K,V 投影
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

        # 局部注意力的高斯偏置 (可学习)
        self.local_bias = nn.Parameter(torch.zeros(self.num_local_heads, 2 * local_window + 1))
        nn.init.normal_(self.local_bias, std=0.01)

        # 全局注意力的可学习偏置
        self.global_bias = nn.Parameter(torch.zeros(self.num_global_heads))

        self.dropout = nn.Dropout(attention_probs_dropout_prob)
        self.output = nn.Linear(hidden_size, hidden_size)

    def _compute_local_attention_mask(self, seq_len, device):
        """计算局部注意力掩码 (滑动窗口)"""
        mask = torch.zeros(seq_len, seq_len, device=device)
        for i in range(seq_len):
            start = max(0, i - self.local_window)
            end = min(seq_len, i + self.local_window + 1)
            mask[i, start:end] = 1
        return mask

    def forward(self, hidden_states, attention_mask=None,
                relative_position_bias=None, layer_idx=None):
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
            attention_mask: (batch, 1, seq_len, seq_len)
            relative_position_bias: (1, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        # 线性投影并分头
        q = self.query(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size)
        k = self.key(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size)
        v = self.value(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_size)

        q = q.permute(0, 2, 1, 3)  # (batch, num_heads, seq_len, head_size)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        # 计算注意力分数
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_size)

        # ===== 异构注意力 =====
        # 分离局部头和全局头
        local_scores = attention_scores[:, :self.num_local_heads, :, :]  # 局部头
        global_scores = attention_scores[:, self.num_local_heads:, :, :]  # 全局头

        # 【局部头】添加高斯窗口偏置
        local_window_mask = self._compute_local_attention_mask(seq_len, device)
        for h in range(self.num_local_heads):
            # 高斯偏置: 距离越近偏置越大
            for d in range(-self.local_window, self.local_window + 1):
                if d >= 0:
                    bias_val = self.local_bias[h, self.local_window + d]
                else:
                    bias_val = self.local_bias[h, self.local_window + d]
                # 对角线偏移d
                local_scores[:, h, torch.arange(seq_len), torch.arange(seq_len) + d] += bias_val \
                    if d >= 0 else bias_val

            # 应用窗口掩码 (窗口外设为负无穷)
            local_scores[:, h] = local_scores[:, h].masked_fill(
                local_window_mask == 0, -10000.0
            )

        # 【全局头】添加可学习偏置
        global_scores = global_scores + self.global_bias.view(1, -1, 1, 1)

        # 合并分数
        attention_scores = torch.cat([local_scores, global_scores], dim=1)

        # 添加相对位置偏置
        if relative_position_bias is not None:
            attention_scores = attention_scores + relative_position_bias

        # 应用mask
        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(attention_mask == 0, -10000.0)

        # Softmax + Dropout
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        # 计算输出
        context = torch.matmul(attention_probs, v)
        context = context.permute(0, 2, 1, 3).contiguous().view(
            batch_size, seq_len, self.hidden_size
        )

        return self.output(context)


class EBERTSelfAttention(nn.Module):
    """将异构注意力集成到BERT的SelfAttention中"""

    def __init__(self, config, num_heads=12, local_ratio=0.5):
        super().__init__()
        if num_heads != config.num_attention_heads:
            config.num_attention_heads = num_heads
        self.attention = HeterogeneousMultiHeadAttention(
            config.hidden_size,
            num_heads,
            config.attention_probs_dropout_prob,
            local_ratio
        )
        self.output = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, attention_mask=None,
                relative_position_bias=None, layer_idx=None):
        attention_output = self.attention(
            hidden_states, attention_mask, relative_position_bias, layer_idx
        )
        attention_output = self.dropout(attention_output)
        return attention_output


class EnhancedEBERTEncoder(nn.Module):
    """增强版E-BERT编码器 - 集成了三项创新的BERT层"""

    def __init__(self, bert_config, num_heads=12, local_ratio=0.5,
                 max_seq_len=512, num_layers=12):
        super().__init__()
        self.num_layers = num_layers

        # 初始化各项创新模块
        self.relative_position_bias = LearnableRelativePositionBias(max_seq_len, num_heads)
        self.hierarchical_mask = CrossLayerHierarchicalMask(num_layers)

        # 替换BERT的自注意力层为异构注意力
        self.attention_layers = nn.ModuleList([
            EBERTSelfAttention(bert_config, num_heads, local_ratio)
            for _ in range(num_layers)
        ])

        # 其他层保持BERT原有结构
        self.intermediate = nn.ModuleList([
            nn.Linear(bert_config.hidden_size, bert_config.intermediate_size)
            for _ in range(num_layers)
        ])
        self.output = nn.ModuleList([
            nn.Linear(bert_config.intermediate_size, bert_config.hidden_size)
            for _ in range(num_layers)
        ])
        self.attention_output = nn.ModuleList([
            nn.Linear(bert_config.hidden_size, bert_config.hidden_size)
            for _ in range(num_layers)
        ])

    def forward(self, hidden_states, attention_mask, entity_boundaries=None):
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
            attention_mask: (batch, seq_len) 原始padding mask
            entity_boundaries: (batch, seq_len, seq_len) 实体边界矩阵
        """
        seq_len = hidden_states.size(1)

        # 获取相对位置偏置
        rel_pos_bias = self.relative_position_bias.get_bias(seq_len)

        for layer_idx in range(self.num_layers):
            # 跨层分层掩码
            layer_mask = self.hierarchical_mask(attention_mask, layer_idx, entity_boundaries)

            # 自注意力层
            residual = hidden_states
            hidden_states = self.attention_layers[layer_idx](
                hidden_states, layer_mask, rel_pos_bias, layer_idx
            )
            hidden_states = hidden_states + residual

            # FFN层
            residual = hidden_states
            hidden_states = self.intermediate[layer_idx](hidden_states)
            hidden_states = F.gelu(hidden_states)
            hidden_states = self.output[layer_idx](hidden_states)
            hidden_states = hidden_states + residual

        return hidden_states


class EntityKnowledgeInjector(nn.Module):
    """实体知识注入模块 - E-BERT核心"""

    def __init__(self, bert_hidden_size=768, entity_vector_dim=768,
                 num_entities=2700000):
        super().__init__()
        # 线性映射矩阵 W: 对齐向量空间
        self.mapping_matrix = nn.Linear(entity_vector_dim, bert_hidden_size, bias=False)
        # 实体向量查找表 (实际使用时加载预训练向量)
        self.entity_embeddings = nn.Embedding(num_entities, entity_vector_dim)
        # 门控融合权重
        self.fusion_gate = nn.Linear(bert_hidden_size * 2, 1)

        nn.init.xavier_uniform_(self.mapping_matrix.weight)

    def forward(self, token_embeddings, entity_ids, entity_positions):
        """
        Args:
            token_embeddings: (batch, seq_len, hidden_size) BERT词嵌入
            entity_ids: (batch, num_entities) 实体ID
            entity_positions: (batch, num_entities) 实体位置
        Returns:
            fused_embeddings: (batch, seq_len, hidden_size) 融合后的嵌入
        """
        # 获取实体向量并映射到BERT空间
        entity_vecs = self.entity_embeddings(entity_ids)  # (batch, num_entities, entity_dim)
        mapped_entity_vecs = self.mapping_matrix(entity_vecs)  # (batch, num_entities, hidden_size)

        # 将实体向量放到对应的token位置
        batch_size, seq_len, hidden_size = token_embeddings.shape
        enhanced_embeddings = token_embeddings.clone()

        for b in range(batch_size):
            for i, pos in enumerate(entity_positions[b]):
                if pos >= 0 and pos < seq_len:
                    # 门控融合
                    gate_input = torch.cat([
                        token_embeddings[b, pos],
                        mapped_entity_vecs[b, i]
                    ], dim=-1)
                    gate = torch.sigmoid(self.fusion_gate(gate_input))
                    enhanced_embeddings[b, pos] = gate * mapped_entity_vecs[b, i] + \
                                                  (1 - gate) * token_embeddings[b, pos]

        return enhanced_embeddings


class ResidualAttention(nn.Module):
    """残差注意力机制 (保持原有实现)"""

    def __init__(self, input_dim, use_cuda=False):
        super(ResidualAttention, self).__init__()
        self.use_cuda = use_cuda
        self.attention_weights = nn.Linear(input_dim, 1, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.5))
        nn.init.xavier_uniform_(self.attention_weights.weight)

    def forward(self, inputs):
        attention_scores = self.attention_weights(inputs).squeeze(-1)
        attention_distribution = torch.softmax(attention_scores, dim=1)
        attended_output = torch.bmm(attention_distribution.unsqueeze(1), inputs).squeeze(1)
        residual_output = inputs + self.residual_scale * attended_output.unsqueeze(1).expand_as(inputs)
        return residual_output, attention_distribution


class E_BERT_wwm_BiGRU_RAt_CRF(nn.Module):
    """
    论文中的完整模型: E-BERT-wwm-BiGRU-RAt-CRF
    实现了三项核心创新:
        1. 可学习相对位置偏置矩阵
        2. 跨层分层掩码矩阵
        3. 异构多头注意力机制
    """

    def __init__(self, bert_config, tagset_size, embedding_dim, hidden_dim,
                 rnn_layers, dropout_ratio, use_cuda, max_seq_len=512,
                 num_heads=12, local_ratio=0.5, enable_entity_injection=False):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.tagset_size = tagset_size
        self.use_cuda = use_cuda
        self.enable_entity_injection = enable_entity_injection

        # 加载 BERT-wwm 模型作为基础
        self.bert = BertModel.from_pretrained(bert_config)
        self.tokenizer = BertTokenizer.from_pretrained(bert_config)

        # 【核心创新】替换BERT的编码器为增强版
        self.enhanced_encoder = EnhancedEBERTEncoder(
            self.bert.config, num_heads, local_ratio, max_seq_len, self.bert.config.num_hidden_layers
        )

        # 实体知识注入模块
        if enable_entity_injection:
            self.entity_injector = EntityKnowledgeInjector(
                bert_hidden_size=self.bert.config.hidden_size,
                entity_vector_dim=embedding_dim
            )

        # BiGRU层
        self.gru = nn.GRU(embedding_dim, hidden_dim,
                          num_layers=rnn_layers, bidirectional=True,
                          dropout=dropout_ratio if rnn_layers > 1 else 0,
                          batch_first=True)
        self.rnn_layers = rnn_layers

        # LayerNorm
        self.layer_norm_bert = nn.LayerNorm(embedding_dim)
        self.layer_norm_gru = nn.LayerNorm(hidden_dim * 2)

        # Dropout
        self.dropout = nn.Dropout(p=dropout_ratio)

        # 残差注意力
        self.attention = ResidualAttention(hidden_dim * 2, use_cuda=use_cuda)

        # 特征融合层
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_ratio * 0.5),
            nn.Linear(hidden_dim, hidden_dim * 2)
        )

        # CRF层 (需要从你的model.crf导入)
        # from model.crf import CRF
        # self.crf = CRF(target_size=tagset_size, average_batch=True, use_cuda=use_cuda)

        # 临时占位，实际使用时取消注释
        self.crf = None

        # 输出线性层
        self.liner = nn.Linear(hidden_dim * 2, tagset_size + 2)

    def get_entity_boundaries(self, input_ids, token_type_ids=None):
        """
        计算实体边界矩阵，用于分层掩码
        基于BERT的token_type_ids或分词信息
        """
        batch_size, seq_len = input_ids.shape
        entity_boundaries = torch.eye(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1, -1)

        if token_type_ids is not None:
            # 基于token_type_ids: 相同segment内的token视为相关
            for b in range(batch_size):
                for i in range(seq_len):
                    for j in range(seq_len):
                        if token_type_ids[b, i] == token_type_ids[b, j]:
                            entity_boundaries[b, i, j] = 1.0

        return entity_boundaries

    def forward_enhanced_bert(self, input_ids, attention_mask, token_type_ids=None,
                              entity_ids=None, entity_positions=None):
        """使用增强版E-BERT的前向传播"""
        # 获取BERT基础词嵌入
        embedding_output = self.bert.embeddings(input_ids, token_type_ids)

        # 实体知识注入
        if self.enable_entity_injection and entity_ids is not None:
            embedding_output = self.entity_injector(
                embedding_output, entity_ids, entity_positions
            )

        # 实体边界矩阵 (用于分层掩码)
        entity_boundaries = self.get_entity_boundaries(input_ids, token_type_ids)

        # 增强版编码器 (包含三项创新)
        encoded_output = self.enhanced_encoder(
            embedding_output, attention_mask, entity_boundaries
        )

        return encoded_output

    def get_output_score(self, input_ids, attention_mask, token_type_ids=None,
                         entity_ids=None, entity_positions=None):
        batch_size = input_ids.size(0)
        seq_length = input_ids.size(1)

        # 增强版E-BERT层 (包含三项创新)
        embeds = self.forward_enhanced_bert(
            input_ids, attention_mask, token_type_ids, entity_ids, entity_positions
        )
        embeds = self.layer_norm_bert(embeds)

        # BiGRU层
        hidden = self.rand_init_hidden(batch_size)
        gru_out, _ = self.gru(embeds, hidden)
        gru_out = self.layer_norm_gru(gru_out)

        # 残差注意力
        gru_out, _ = self.attention(gru_out)

        # 特征融合
        fused = self.feature_fusion(gru_out)
        gru_out = gru_out + 0.3 * fused

        # 输出
        gru_out = gru_out.contiguous().view(-1, self.hidden_dim * 2)
        d_gru_out = self.dropout(gru_out)
        l_out = self.liner(d_gru_out)
        gru_feats = l_out.contiguous().view(batch_size, seq_length, -1)

        return gru_feats

    def rand_init_hidden(self, batch_size):
        if self.use_cuda:
            return torch.randn(2 * self.rnn_layers, batch_size, self.hidden_dim).cuda()
        else:
            return torch.randn(2 * self.rnn_layers, batch_size, self.hidden_dim)

    def forward(self, input_ids, attention_mask, token_type_ids=None,
                entity_ids=None, entity_positions=None):
        gru_feats = self.get_output_score(
            input_ids, attention_mask, token_type_ids, entity_ids, entity_positions
        )
        if self.crf is not None:
            scores, tag_seq = self.crf._viterbi_decode(gru_feats, attention_mask.byte())
        else:
            # 临时方案：直接取最大概率标签
            tag_seq = torch.argmax(gru_feats, dim=-1)
        return tag_seq

    def neg_log_likelihood_loss(self, input_ids, attention_mask, tags,
                                token_type_ids=None, entity_ids=None,
                                entity_positions=None):
        gru_feats = self.get_output_score(
            input_ids, attention_mask, token_type_ids, entity_ids, entity_positions
        )

        if self.crf is not None:
            loss_value = self.crf.neg_log_likelihood_loss(gru_feats, attention_mask, tags)
        else:
            # 临时方案：交叉熵损失
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss_value = loss_fct(
                gru_feats.view(-1, self.tagset_size + 2),
                tags.view(-1)
            )

        batch_size = gru_feats.size(0)
        loss_value /= float(batch_size)

        # 辅助交叉熵损失
        cross_entropy_loss_value = self.calculate_cross_entropy_loss(gru_feats, attention_mask, tags)
        total_loss = loss_value + 0.3 * cross_entropy_loss_value

        return total_loss

    def calculate_cross_entropy_loss(self, logits, mask, tags):
        batch_size, seq_len, num_tags = logits.size()
        logits = logits.view(-1, num_tags)
        tags = tags.view(-1)
        active_loss = mask.view(-1) == 1
        active_logits = logits[active_loss]
        active_tags = tags[active_loss]

        log_probs = F.log_softmax(active_logits, dim=-1)
        nll_loss = F.nll_loss(log_probs, active_tags, reduction='mean')

        # 标签平滑
        smoothing = 0.1
        confidence = 1.0 - smoothing
        smooth_loss = -log_probs.mean(dim=-1).mean()

        return confidence * nll_loss + smoothing * smooth_loss

    def predict(self, input_ids, attention_mask, token_type_ids=None,
                entity_ids=None, entity_positions=None):
        gru_feats = self.get_output_score(
            input_ids, attention_mask, token_type_ids, entity_ids, entity_positions
        )

        if self.crf is not None:
            scores, tag_seq = self.crf._viterbi_decode(gru_feats, attention_mask.byte())
        else:
            tag_seq = torch.argmax(gru_feats, dim=-1)

        return tag_seq


# 使用示例
def create_model(bert_config_path, tagset_size, use_cuda=True):
    """创建模型的工厂函数"""
    model = E_BERT_wwm_BiGRU_RAt_CRF(
        bert_config=bert_config_path,
        tagset_size=tagset_size,
        embedding_dim=768,
        hidden_dim=256,
        rnn_layers=2,
        dropout_ratio=0.5,
        use_cuda=use_cuda,
        max_seq_len=512,
        num_heads=12,
        local_ratio=0.5,  # 50%局部头, 50%全局头
        enable_entity_injection=False  # 如需实体注入，设为True并准备实体向量
    )
    return model
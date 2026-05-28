"""查询扩展模块：同义词替换 + 多query生成，提高召回率"""
import re

# 同义词词典：每组词可互相替换
SYNONYM_GROUPS = [
    # 疑问词
    ["怎么", "如何", "咋", "怎样", "咋样"],
    ["什么", "啥", "甚么"],
    ["为什么", "为何", "为啥", "原因是"],
    ["可以", "能", "能够", "支持", "允许"],
    ["是不是", "是否", "对吗", "对不对", "真的吗"],

    # 操作类
    ["退款", "退钱", "退货", "退订", "取消订单"],
    ["注册", "开通", "创建账号", "申请账号"],
    ["登录", "登陆", "登入", "签到"],
    ["下载", "安装", "部署", "配置"],
    ["删除", "移除", "清除", "去掉", "取消"],
    ["修改", "更改", "变更", "更新", "调整"],
    ["上传", "导入", "添加", "提交"],
    ["导出", "下载", "备份", "保存"],
    ["联系", "咨询", "拨打", "找客服"],

    # 概念类
    ["是什么", "什么意思", "是啥", "定义", "概念"],
    ["区别", "不同", "差异", "对比"],
    ["优点", "优势", "好处", "长处"],
    ["缺点", "劣势", "不足", "坏处"],
    ["教程", "指南", "入门", "学习", "怎么学"],
    ["推荐", "建议", "有什么好的", "哪个好"],

    # 知识领域
    ["人工智能", "AI", "机器学习", "深度学习"],
    ["编程", "写代码", "开发", "编码"],
    ["数据库", "DB", "数据存储"],
    ["云计算", "云服务", "上云"],
    ["区块链", "web3", "去中心化"],
    ["量子计算", "量子计算机", "量子力学"],
]

# 构建反向索引：词 → 所在组
_SYNONYM_MAP = {}
for group in SYNONYM_GROUPS:
    for word in group:
        _SYNONYM_MAP[word] = group


def augment_query(query):
    """对用户query进行同义词扩展，返回多个候选query"""
    queries = [query]
    found_synonyms = set()

    # 找到query中包含的词，获取其同义词
    for word, group in _SYNONYM_MAP.items():
        if word in query:
            for synonym in group:
                if synonym != word and synonym not in found_synonyms:
                    found_synonyms.add(synonym)
                    # 替换生成新query
                    new_q = query.replace(word, synonym)
                    if new_q != query and new_q not in queries:
                        queries.append(new_q)

    # 最多返回5个扩展query
    return queries[:5]


def extract_keywords(query):
    """提取query中的关键词，用于辅助检索"""
    # 移除常见停用词
    stopwords = {"的", "了", "吗", "呢", "吧", "啊", "是", "在", "有", "和",
                 "与", "或", "但", "而", "就", "都", "也", "还", "只", "又",
                 "我", "你", "他", "她", "它", "我们", "你们", "他们",
                 "这", "那", "这个", "那个", "什么", "怎么", "如何"}
    words = re.findall(r'[一-鿿]+|[a-zA-Z]+', query)
    keywords = [w for w in words if w not in stopwords and len(w) > 1]
    return keywords

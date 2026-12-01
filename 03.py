# 标准库：os 用来读环境变量、拼路径；warnings 用来屏蔽一条维护状态提示
import os
import warnings

# 导入 dotenv，用来读取项目里的 .env 文件
from dotenv import load_dotenv

# 立刻加载 .env，让后面的 OpenAI 客户端能读到密钥
load_dotenv(override=True)

# langchain-community 已进入日落阶段，但本章仍要用它的 SitemapLoader 和
# SKLearnVectorStore；这里只屏蔽这一条"包停止维护"的提示，其他警告照常抛出
warnings.filterwarnings(
    "ignore",
    message="`langchain-community` is being sunset",
    category=DeprecationWarning,
)

# 关键：langchain-community 在**导入时**就会读取 USER_AGENT 拼默认请求头，
# 所以必须在 import 之前设好，写在 import 之后是不生效的
os.environ.setdefault("USER_AGENT", "langsmith-lesson/0.1.0")

# 导入 OpenAI 客户端
from openai import OpenAI

# 导入按字符递归切分文档的工具
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 导入站点地图加载器，用来抓取文档网页
from langchain_community.document_loaders.sitemap import SitemapLoader

# 导入基于 scikit-learn 的向量库
from langchain_community.vectorstores import SKLearnVectorStore

# 导入 OpenAI 的文本向量化模型
from langchain_openai import OpenAIEmbeddings

# 模型提供商名称
MODEL_PROVIDER = "deepseek"
# 默认使用的模型
MODEL_NAME = "deepseek-v4-flash"
# 应用版本号
APP_VERSION = 1.0
# 系统提示词：规定模型如何根据检索到的内容回答
RAG_SYSTEM_PROMPT = """你是一个问答助手。
请根据检索到的上下文，回答对话中的最新问题。
如果不知道答案，就直接说不知道。
最多用三句话，回答要简洁。
"""


# 定义函数：返回可直接检索的向量库检索器
def get_vector_db_retriever():
    # 开始拼接向量库文件 union.parquet 的路径
    persist_path = os.path.join(
        # 脚本所在目录，再进入 resources 子目录
        os.path.dirname(os.path.abspath(__file__)),
        "resources",
        "union.parquet",
        # 路径拼接结束
    )
    # 创建 OpenAI 向量化模型，用来把文本变成向量
    embd = OpenAIEmbeddings()

    # 向量库文件已存在时直接加载，不再重新抓取
    if os.path.exists(persist_path):
        # 从 parquet 文件恢复向量库
        vectorstore = SKLearnVectorStore(
            # 使用上面的向量化模型，并指定已保存的文件
            embedding=embd,
            persist_path=persist_path,
            serializer="parquet",
            # 向量库参数结束
        )
        # 把向量库包装成检索器并返回
        return vectorstore.as_retriever()

    # 文件不存在时，抓取 LangSmith 文档并建立新的向量库
    ls_docs_sitemap_loader = SitemapLoader(
        # 文档站点的 sitemap 地址
        web_path="https://docs.langchain.com/sitemap.xml",
        # 只保留 LangSmith 文档页面
        filter_urls=["https://docs.langchain.com/langsmith/"],
        # 单个页面失败时继续抓其余页面
        continue_on_failure=True,
        # 加载器参数结束
    )
    # 按 sitemap 下载页面，解析成文档列表
    ls_docs = ls_docs_sitemap_loader.load()

    # 按 token 数切分长文档
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        # 每段最多 500 个 token，相邻段不重叠
        chunk_size=500,
        chunk_overlap=0,
        # 切分参数结束
    )
    # 把抓到的文档切成小段
    doc_splits = text_splitter.split_documents(ls_docs)

    # 用文档片段和向量模型新建向量库，并准备写入 parquet
    vectorstore = SKLearnVectorStore.from_documents(
        # 待入库的文档片段
        documents=doc_splits,
        # 用来计算向量的模型
        embedding=embd,
        # 向量库保存位置
        persist_path=persist_path,
        # 用 parquet 格式保存
        serializer="parquet",
        # 建库参数结束
    )
    # 把向量库写到磁盘
    vectorstore.persist()
    # 把新建的向量库包装成检索器并返回
    return vectorstore.as_retriever()


# 创建 OpenAI 客户端，密钥来自环境变量
openai_client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
)
# 准备好向量检索器，后面每次提问都用它
retriever = get_vector_db_retriever()

# 说明 retrieve_documents：根据用户问题，从向量库中取出相关文档
"""
retrieve_documents
- 根据用户问题，从向量库中取出相关文档
"""


# 定义函数：按问题检索相关文档
def retrieve_documents(question: str):
    # 调用检索器，返回匹配到的文档
    return retriever.invoke(question)


# 说明 generate_response：整理好输入后调用 call_openai，生成模型回答
"""
generate_response
- 整理好输入后调用 `call_openai`，生成模型回答
"""


# 定义函数：把文档和问题拼成消息，再交给模型
def generate_response(question: str, documents):
    # 把每篇文档的正文用空行连成一段上下文
    formatted_docs = "\n\n".join(doc.page_content for doc in documents)
    # 组装发给模型的消息列表
    messages = [
        # 第一条是系统提示，规定回答方式
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        # 第二条是用户消息，包含上下文和问题
        {
            # 角色为用户
            "role": "user",
            # 把检索内容和问题写进消息正文
            "content": f"上下文：{formatted_docs} \n\n 问题：{question}",
            # 这条用户消息结束
        },
        # 消息列表结束
    ]
    # 把消息交给模型并返回结果
    return call_openai(messages)


# 说明 call_openai：返回 OpenAI 的对话补全结果
"""
call_openai
- 返回 OpenAI 的对话补全结果
"""


# 定义函数：调用 OpenAI 对话接口
def call_openai(
    # 对话消息、模型名和温度；模型默认用上面的 MODEL_NAME，温度默认 0
    messages: list[dict],
    model: str = MODEL_NAME,
    temperature: float = 0.0,
    # 标注返回类型为字符串
) -> str:
    # 发起一次对话补全请求
    return openai_client.chat.completions.create(
        # 使用的模型
        model=model,
        # 对话消息
        messages=messages,
        # 温度，0 表示输出尽量稳定
        temperature=temperature,
        # 请求参数结束
    )


# 说明 rag：先检索文档，再生成回答并返回文本
"""
rag
- 调用 `retrieve_documents` 获取文档
- 调用 `generate_response`，根据这些文档生成回答
- 返回模型的回答
"""


# 定义函数：先检索，再生成回答
def rag(question: str):
    # 按问题取出相关文档
    documents = retrieve_documents(question)
    # 根据文档生成模型回复
    response = generate_response(question, documents)
    # 从回复里取出文本内容
    return response.choices[0].message.content


# 要提问的示例问题
question = "LangSmith 是用来做什么的？"
# 跑一遍完整的检索问答
ai_answer = rag(question)
# 把回答打印到终端
print(ai_answer)

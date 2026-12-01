# 导入 traceable：加上它，函数调用就会在 LangSmith 上生成一条 Run
from langsmith import traceable

# 导入 load_dotenv：读取同目录下的 .env 文件
from dotenv import load_dotenv

# 立刻加载 .env，把里面的环境变量读进当前进程
load_dotenv()


# 不带参数的装饰器：Run 的名字默认就是函数名 add
@traceable
# 被追踪的函数：写法与普通函数完全一样
def add(a: int, b: int) -> int:
    # 正常写业务逻辑，装饰器不会改变函数行为
    return a + b


# 调用函数，这次调用会被记录成一条 Run
result = add(3, 4)

# 打印返回值，确认函数本身没被装饰器改坏
print("3 + 4 =", result)

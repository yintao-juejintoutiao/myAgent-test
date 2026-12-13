import pandas as pd
import random

# 1. 定义随机数据池（模拟企业微服务系统）
services = ["订单服务", "商品服务", "库存服务", "支付网关", "用户中心", "物流追踪", "消息通知", "积分系统", "网关路由", "认证授权中心"]
environments = ["生产环境", "预发布环境", "测试环境", "开发环境"]
owners = ["张三", "李四", "王五", "赵六", "陈七", "刘八", "周九", "吴十", "郑十一", "孙十二"]
statuses = ["运行中", "已降级", "熔断保护", "升级维护", "异常崩溃"]
databases = ["PostgreSQL", "MySQL", "Redis", "MongoDB", "Elasticsearch"]

data = []
print("正在生成 1000 行模拟数据...")

# 2. 循环生成 1000 行数据
for i in range(1, 1001):
    service = random.choice(services)
    env = random.choice(environments)
    owner = random.choice(owners)
    status = random.choice(statuses)
    db = random.choice(databases)
    
    # 模拟性能指标
    cpu = round(random.uniform(10.0, 95.0), 2)
    memory = round(random.uniform(128.0, 4096.0), 2)
    error_rate = round(random.uniform(0.0, 5.0), 3)
    latency = random.randint(10, 1500)
    
    # 3. 最关键的一步：拼装自然语言
    # 为了让向量模型更容易理解，把这一行的所有信息拼成一段通顺的话
    row_text = f"服务名称：{service}。所属环境：{env}。负责人：{owner}。当前状态：{status}。使用的数据库：{db}。CPU使用率：{cpu}%。内存占用：{memory}MB。请求错误率：{error_rate}%。平均响应延迟：{latency}ms。"
    
    data.append({
        "服务ID": f"SRV-{i:04d}",
        "服务名称": service,
        "环境": env,
        "负责人": owner,
        "当前状态": status,
        "关联数据库": db,
        "CPU使用率(%)": cpu,
        "内存(MB)": memory,
        "错误率(%)": error_rate,
        "延迟(ms)": latency,
        "综合描述": row_text # 这一列就是专门用来做向量化的文本
    })

# 4. 转成 DataFrame 并导出
df = pd.DataFrame(data)
df.to_excel("mock_data.xlsx", index=False)
print("成功生成 1000 行数据，文件名为 mock_data.xlsx！")

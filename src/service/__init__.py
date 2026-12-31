# 本包连接工作台与后端业务。先从 server.main 看启动，再读 api.Backend.routes 和 chat.ChatService。
# 保持包初始化无副作用，导入某个业务模块时无需启动服务或打开数据库。

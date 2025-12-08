# AWS 部署检查清单

## ✅ 容器化方案检查

### 1. Dockerfile 检查
- ✅ 使用 Python 3.9-slim 基础镜像
- ✅ 安装系统依赖（gcc, curl）
- ✅ 正确复制 requirements.txt 和 config.yml
- ✅ 创建必要的目录（models, data）
- ✅ 健康检查配置正确
- ✅ 使用 `python app.py` 启动（从 config.yml 读取端口）

### 2. Dockerfile.aws (AWS 专用)
- ✅ 包含 AWS CLI v2 安装
- ✅ 包含 docker-entrypoint.sh 用于启动时下载模型
- ✅ 支持从 S3 自动下载模型文件

### 3. docker-entrypoint.sh
- ✅ 检查 MODEL_S3_BUCKET 环境变量
- ✅ 自动从 S3 下载模型文件
- ✅ 错误处理完善

### 4. .dockerignore
- ✅ 排除不必要的文件（模型、数据、git、IDE 等）
- ✅ 减小镜像大小

### 5. docker-compose.yml
- ✅ 健康检查使用 Python（不依赖 curl）
- ✅ 环境变量配置正确
- ✅ 卷挂载配置

## ✅ 代码检查

### 1. app.py
- ✅ 使用 config.yml 读取 API 配置（host, port, title）
- ✅ 使用 config.yml 读取模型路径
- ✅ 启动时检查模型文件是否存在
- ✅ 错误处理完善

### 2. 配置管理
- ✅ config.yml 包含所有必要配置
- ✅ config_loader.py 能正确加载配置
- ✅ 支持环境变量覆盖

### 3. 路径处理
- ✅ 所有硬编码路径已替换为配置读取
- ✅ 支持相对路径和绝对路径

## 📋 AWS 部署前准备

### 1. 模型文件上传到 S3
```bash
# 创建 S3 bucket
aws s3 mb s3://studytime-prediction-models-dev

# 上传模型文件
aws s3 cp models/baseline_model.pkl s3://studytime-prediction-models-dev/models/
aws s3 cp models/preprocessor.pkl s3://studytime-prediction-models-dev/models/
```

### 2. Docker 镜像构建和推送
```bash
# 使用 Dockerfile.aws 构建（包含 AWS CLI）
docker build -f Dockerfile.aws -t studytime-prediction:aws .

# 或者使用标准 Dockerfile（如果模型通过 EFS/挂载提供）
docker build -t studytime-prediction:latest .

# 推送到 ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

docker tag studytime-prediction:aws <account-id>.dkr.ecr.us-east-1.amazonaws.com/studytime-prediction:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/studytime-prediction:latest
```

### 3. ECS 任务定义环境变量
需要设置以下环境变量：
- `OPENAI_API_KEY`: OpenAI API 密钥（存储在 Secrets Manager）
- `MODEL_S3_BUCKET`: S3 bucket 名称（用于下载模型）
- `MODEL_S3_PREFIX`: S3 前缀（可选，默认 "models/"）
- `AWS_REGION`: AWS 区域（用于 S3 访问）

### 4. IAM 角色权限
ECS 任务角色需要以下权限：
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:ListBucket"
      ],
      "Resource": [
        "arn:aws:s3:::studytime-prediction-models-dev",
        "arn:aws:s3:::studytime-prediction-models-dev/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": [
        "logs:CreateLogGroup",
        "logs:CreateLogStream",
        "logs:PutLogEvents"
      ],
      "Resource": "arn:aws:logs:*:*:*"
    }
  ]
}
```

## 🔍 测试检查

### 本地 Docker 测试
```bash
# 1. 构建镜像
docker build -f Dockerfile.aws -t studytime-prediction:test .

# 2. 测试运行（需要模型文件）
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=your_key \
  -e MODEL_S3_BUCKET=your-bucket \
  -v $(pwd)/models:/app/models \
  studytime-prediction:test

# 3. 测试健康检查
curl http://localhost:8000/health

# 4. 测试预测
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"model_type": "baseline", ...}'
```

### 配置验证
```bash
# 验证 config.yml 语法
python -c "import yaml; yaml.safe_load(open('config.yml'))"

# 验证配置加载
python -c "from src.config_loader import get_value; print(get_value('api', 'port'))"
```

## ⚠️ 常见问题

### 1. 模型文件未找到
- 检查 S3 bucket 名称和路径是否正确
- 检查 IAM 角色权限
- 检查 docker-entrypoint.sh 日志

### 2. 端口冲突
- 确保 config.yml 中的端口与 ECS 任务定义一致
- 检查安全组规则

### 3. 健康检查失败
- 增加 start_period 时间（模型下载需要时间）
- 检查应用日志

### 4. 配置加载失败
- 确保 config.yml 在镜像中
- 检查文件路径

## 📝 部署步骤总结

1. ✅ 上传模型到 S3
2. ✅ 构建 Docker 镜像（使用 Dockerfile.aws）
3. ✅ 推送到 ECR
4. ✅ 配置 ECS 任务定义（环境变量、IAM 角色）
5. ✅ 配置 ALB 健康检查
6. ✅ 部署并测试

## 🎯 优化建议

1. **模型缓存**: 考虑使用 EFS 挂载模型目录，避免每次启动下载
2. **健康检查**: 增加模型就绪检查，确保模型下载完成后再标记为健康
3. **日志**: 配置 CloudWatch Logs 收集应用日志
4. **监控**: 设置 CloudWatch 指标和告警
5. **安全**: 使用 Secrets Manager 存储 API 密钥


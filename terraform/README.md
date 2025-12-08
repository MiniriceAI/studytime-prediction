# Terraform AWS Deployment

This directory contains Terraform configuration for deploying the Student Assignment Time Prediction service to AWS using ECS Fargate and Application Load Balancer.

## Prerequisites

1. AWS CLI configured with appropriate credentials
2. Terraform installed (>= 1.0)
3. Docker image pushed to ECR (or use public registry)

## Setup

1. **Build and push Docker image to ECR:**

```bash
# Authenticate to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

# Build image
docker build -t student-time-prediction .

# Tag and push
docker tag student-time-prediction:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/student-time-prediction:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/student-time-prediction:latest
```

2. **Create terraform.tfvars file:**

```hcl
aws_region        = "us-east-1"
project_name      = "student-time-prediction"
environment       = "dev"
container_image   = "<account-id>.dkr.ecr.us-east-1.amazonaws.com/student-time-prediction:latest"
openai_api_key    = "your-openai-api-key"
model_s3_bucket   = "student-time-prediction-models-dev"
subnet_ids        = ["subnet-xxx", "subnet-yyy"]  # Your VPC subnets
desired_count     = 1
cpu               = 512
memory            = 1024
```

3. **Initialize and apply:**

```bash
terraform init
terraform plan
terraform apply
```

## Upload Model to S3

After training the model locally, upload it to S3:

```bash
aws s3 cp models/baseline_model.pkl s3://<bucket-name>/models/baseline_model.pkl
aws s3 cp models/preprocessor.pkl s3://<bucket-name>/models/preprocessor.pkl
```

## Outputs

After deployment, Terraform will output:
- ALB DNS name (use this to access the API)
- S3 bucket name
- ECS cluster and service names
- CloudWatch log group

## Cleanup

To destroy all resources:

```bash
terraform destroy
```

## Notes

- For production, consider:
  - Using HTTPS (ACM certificate + HTTPS listener)
  - Setting up auto-scaling
  - Using existing VPC/subnets
  - Enabling container insights
  - Setting up CloudWatch alarms
  - Using AWS Secrets Manager rotation for API keys


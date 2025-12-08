#!/bin/bash
# Script to download models from S3 for AWS deployment
# Usage: ./download_models.sh <s3-bucket-name> [s3-prefix]

set -e

S3_BUCKET=${1:-""}
S3_PREFIX=${2:-"models/"}
MODELS_DIR="./models"

if [ -z "$S3_BUCKET" ]; then
    echo "Error: S3 bucket name is required"
    echo "Usage: ./download_models.sh <s3-bucket-name> [s3-prefix]"
    exit 1
fi

echo "Downloading models from s3://${S3_BUCKET}/${S3_PREFIX} to ${MODELS_DIR}..."

# Create models directory if it doesn't exist
mkdir -p ${MODELS_DIR}

# Download models from S3
aws s3 sync s3://${S3_BUCKET}/${S3_PREFIX} ${MODELS_DIR} --exclude "*" --include "*.pkl"

if [ $? -eq 0 ]; then
    echo "✓ Models downloaded successfully"
    ls -lh ${MODELS_DIR}/
else
    echo "✗ Error downloading models from S3"
    exit 1
fi


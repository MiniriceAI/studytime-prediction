#!/bin/bash
# Docker entrypoint script for AWS deployment
# Downloads models from S3 if MODEL_S3_BUCKET is set

set -e

# Download models from S3 if bucket is specified
if [ -n "$MODEL_S3_BUCKET" ]; then
    echo "Downloading models from S3 bucket: $MODEL_S3_BUCKET"
    
    S3_PREFIX=${MODEL_S3_PREFIX:-"models/"}
    
    # Use AWS CLI to download models
    aws s3 sync s3://${MODEL_S3_BUCKET}/${S3_PREFIX} ./models/ \
        --exclude "*" \
        --include "*.pkl" \
        --quiet
    
    if [ $? -eq 0 ]; then
        echo "✓ Models downloaded successfully from S3"
        ls -lh ./models/ 2>/dev/null || echo "Models directory is empty"
    else
        echo "⚠ Warning: Failed to download models from S3, continuing anyway..."
    fi
else
    echo "ℹ MODEL_S3_BUCKET not set, skipping S3 model download"
    echo "  Models should be available in ./models/ directory or mounted as volume"
fi

# Execute the main command
exec "$@"


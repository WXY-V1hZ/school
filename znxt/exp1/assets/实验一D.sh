#!/bin/bash
MODEL="EntropyYue/chatglm3"
URL="http://127.0.0.1:11434/api/generate"

echo "=== 卸载模型，确保冷状态 ==="
ollama stop $MODEL
ollama ps

echo "=== 加载前内存 ==="
free -h | tee mem_before.txt

echo "=== 发送请求触发加载与推理 ==="
curl -s $URL -H "Content-Type: application/json" -d "{
  \"model\": \"$MODEL\",
  \"prompt\": \"请生成一段关于春天的描述。\",
  \"stream\": false,
  \"keep_alive\": \"5m\",
  \"options\": {\"num_predict\": 128}
}" | tee response_d.json

echo "=== 加载后内存 ==="
free -h | tee mem_after_load.txt

echo "=== 进程资源 ==="
ps aux | grep -i ollama | grep -v grep | tee ollama_ps.log

echo "=== 卸载模型 ==="
ollama stop $MODEL

echo "=== 卸载后内存 ==="
free -h | tee mem_after_unload.txt
#!/bin/bash
MODEL="EntropyYue/chatglm3"
URL="http://127.0.0.1:11434/api/generate"
LOG="taskD_numpredict_results.json"

echo "[]" > $LOG

PROMPT="请介绍大语言模型推理过程中的主要计算步骤，要求分条说明，并给出尽可能完整的解释。"

for np in 64 128 256; do
  echo "=========================================="
  echo "正在测试 num_predict: $np"
  
  RES=$(curl -s $URL -H "Content-Type: application/json" -d "{
    \"model\": \"$MODEL\",
    \"prompt\": \"$PROMPT\",
    \"stream\": false,
    \"options\": {
      \"temperature\": 0.1,
      \"num_ctx\": 2048,
      \"num_predict\": $np
    }
  }")
  
  # 提取并显示关键指标
  echo "$RES" | python3 -c "
import sys, json
data = json.load(sys.stdin)
print('--- 输出文本 ---')
print(data.get('response', ''))
print('----------------')
print(f\"实际输出Token数: {data.get('eval_count')}\")
print(f\"结束原因(done_reason): {data.get('done_reason')}\")
print(f\"总响应时间: {data.get('total_duration') / 1e9:.2f} 秒\")
"
  echo "{\"num_predict\": $np, \"result\": $RES}" >> $LOG
done
echo "测试完成，结果已保存至 $LOG"
#!/bin/bash
MODEL="EntropyYue/chatglm3"
URL="http://127.0.0.1:11434/api/generate"
LOG="taskA_temperature_results.json"

echo "[]" > $LOG

PROMPT="你是一名《智能计算系统》课程的实验教学设计助手。\n\n现在需要面向计算机科学与技术专业的本科二年级学生，设计一个与人工智能相关的实验项目。\n\n**实验设计要求：**\n1. 实验项目必须同时涉及以下三个技术主题：大语言模型（LLM）、边缘计算（Edge Computing）、智能问答系统。\n2. 实验应能够在普通个人计算机或移动设备上完成，不依赖昂贵的专用硬件。\n3. 实验内容应具有一定的创新性，同时具有实际可操作性。\n4. 请设计一个具有吸引力的实验题目，并给出三个具体的实验步骤。\n5. 每个实验步骤应说明学生需要完成的操作，而不是仅描述理论知识。\n\n**请严格按照以下格式输出，不要添加其他内容：**\n实验题目：[填写实验题目]\n\n实验目标：[用一句话说明实验要实现的主要功能]\n\n实验步骤：\n1. [具体操作步骤一]\n2. [具体操作步骤二]\n3. [具体操作步骤三]\n\n创新点：[用一句话说明该实验的特色或创新之处]"

for temp in 0.1 0.5 1.0; do
  echo "=========================================="
  echo "正在测试 Temperature: $temp (重复3次)"
  for i in 1 2 3; do
    echo "--- 第 $i 次 ---"
    RES=$(curl -s $URL -H "Content-Type: application/json" -d "{
      \"model\": \"$MODEL\",
      \"prompt\": \"$PROMPT\",
      \"stream\": false,
      \"options\": {
        \"temperature\": $temp,
        \"top_p\": 0.9,
        \"num_ctx\": 2048,
        \"num_predict\": 256,
        \"seed\": 42,
        \"stop\": [\"创新点：\"]
      }
    }")
    echo "$RES" | python3 -m json.tool --no-ensure-ascii
    # 将结果追加记录到文件
    echo "{\"temp\": $temp, \"run\": $i, \"result\": $RES}" >> $LOG
  done
done
echo "测试完成，结果已保存至 $LOG"
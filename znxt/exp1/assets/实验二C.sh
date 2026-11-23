cat << 'EOF' > test.py
import json
import urllib.request

MODEL = "EntropyYue/chatglm3"
URL = "http://127.0.0.1:11434/api/generate"
LOG = "taskC_numctx_results.json"

filler = "智能计算系统课程是计算机专业的核心课程，涵盖芯片、算法与系统的协同设计。学生需要掌握底层硬件架构与上层人工智能算法的结合。"
info_tail = "【重要信息】最终实验提交日期：第16教学周。"
long_text = filler * 15 + "\n\n" + info_tail

Q = "请根据以上材料回答：最终实验提交日期是什么？只需回答具体内容。"
FULL_PROMPT = long_text + "\n\n" + Q

results = []

for ctx in [1024, 2048, 4096]:
    print(f"==========================================")
    print(f"正在测试 num_ctx: {ctx}")
    
    payload = {
        "model": MODEL,
        "prompt": FULL_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": ctx,
            "num_predict": 32
        }
    }
    
    # 将 dict 转换为 JSON 字符串并编码
    data_bytes = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(URL, data=data_bytes, headers={'Content-Type': 'application/json'})
    
    try:
        # 发送请求，设置 120 秒超时
        with urllib.request.urlopen(req, timeout=120) as response:
            resp_data = response.read().decode('utf-8')
            data = json.loads(resp_data)
            
            if "error" in data:
                print(f"❌ Ollama 报错: {data['error']}")
            else:
                print(f"回答: {data.get('response', '').strip()}")
                print(f"提示词Token数: {data.get('prompt_eval_count', 'N/A')}")
                td = data.get("total_duration")
                if td:
                    print(f"耗时: {td / 1e9:.2f} 秒")
                else:
                    print("耗时: N/A")
            
            results.append({"num_ctx": ctx, "response": data})
            
    except urllib.error.HTTPError as e:
        print(f"❌ HTTP 错误: {e.code} - {e.reason}")
        err_body = e.read().decode('utf-8')
        print(f"报错详情: {err_body}")
        results.append({"num_ctx": ctx, "error": err_body})
    except Exception as e:
        print(f"❌ 请求异常: {e}")
        results.append({"num_ctx": ctx, "error": str(e)})

with open(LOG, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n测试完成，结果已保存至 {LOG}")
EOF

python test.py
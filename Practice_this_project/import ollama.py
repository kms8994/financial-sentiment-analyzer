import requests

def call_ollama(prompt: str) -> str:
    resp = requests.post(
        "http://localhost:11434/api/generate",
        json = {
            "model": "gemma3:1b",
            "prompt": prompt,
            "stream": False,          
            "options": {
                "temperature": 0.2,   
                "num_predict": 512
            }
        }
    )

    return resp.json()["response"]

result = call_ollama(input("질문을 입력하세요: "))
print(result)
import requests, json, sys
url = 'http://127.0.0.1:8000/query'
payload = {"query": "what is the tamilnadu cm"}
try:
    r = requests.post(url, json=payload)
    print('Status:', r.status_code)
    print('Response:', r.text)
except Exception as e:
    print('Error:', e)
    sys.exit(1)

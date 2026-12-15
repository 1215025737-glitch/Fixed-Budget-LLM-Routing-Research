"""Original request format for the packaged models."""

PROMPT = ("Answer the multiple choice question. Return only a JSON object with the single key answer, "
          "whose value is the uppercase option letter. No explanation.")

def payload(q,m):
    request = {"model": m, "messages": [{"role":"system","content":PROMPT},
            {"role":"user","content":q["question"]+'\nReturn only {"answer":"<letter>"}.'}],
            "max_tokens":48, "temperature":0, "enable_thinking":False, "stream":False,
            "response_format":{"type":"json_object"}}
    return request

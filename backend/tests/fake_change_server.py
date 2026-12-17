"""A tiny stdio MCP server for the changeSet tests. Its records live in the JSON file named by argv[1].

Faults are chosen by the call itself: `fault` = refuse (error, nothing changed), partial (changed, then error),
silent (says ok, changes nothing), crash (changed, then no answer at all), meddle (refused, while someone else
changes item 1).
"""

import json
import sys
from pathlib import Path

STORE = Path(sys.argv[1])


def call(name, args):
    data = json.loads(STORE.read_text(encoding="utf-8"))
    items, fault = data["items"], args.get("fault")
    if name == "get_item":
        key = str(args["id"])
        if key not in items:
            return {"error": "item not found"}
        return {"item": items[key]}
    if fault == "refuse":
        return {"error": "refused"}
    if fault == "meddle":
        items["1"]["price"] = 777
        STORE.write_text(json.dumps(data), encoding="utf-8")
        return {"error": "refused"}
    if fault == "soft_refuse":
        return {"data": {"success": False, "message": "not allowed"}}
    if fault != "silent":
        if name == "create_item":
            key = str(data["next"])
            data["next"] += 1
            items[key] = {"id": int(key), "price": args["price"]}
        elif name == "update_item":
            key = str(args["id"])
            items[key]["price"] = args["price"]
        elif name == "delete_item":
            key = str(args["id"])
            del items[key]
        else:
            return {"error": f"unknown tool {name}"}
        STORE.write_text(json.dumps(data), encoding="utf-8")
    if fault == "crash":
        sys.exit(1)
    if fault == "partial":
        return {"error": "failed half way"}
    return {"data": {"id": int(key) if fault != "silent" else 0}}


for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    result = {}
    if message["method"] == "tools/call":
        answer = call(message["params"]["name"], message["params"]["arguments"])
        if "error" in answer:
            result = {"isError": True, "content": [{"type": "text", "text": answer["error"]}]}
        else:
            result = {"content": [], "structuredContent": answer.get("data", answer)}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)

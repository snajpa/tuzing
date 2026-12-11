import ipaddress

def transform(data):
    return [{'input':s,'valid':bool('.' in s or ':' in s),'version':6 if ':' in s else 4,'canonical':s} for s in data['addresses']]

if __name__ == '__main__':
    import json, sys
    from pathlib import Path
    result = transform(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False) + '\n')
    print('Delivered ' + sys.argv[2])

from html.parser import HTMLParser
import re

def transform(data):
    return {'hrefs':re.findall(r'href="([^"]+)"',data['html'])}

if __name__ == '__main__':
    import json, sys
    from pathlib import Path
    result = transform(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False) + '\n')
    print('Delivered ' + sys.argv[2])

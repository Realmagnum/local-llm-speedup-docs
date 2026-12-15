"""Два опыта для доклада. Только localhost, стандартная библиотека Python 3.10+."""
import argparse, json, secrets, sys, time, urllib.request, urllib.error
from pathlib import Path

BASE = 'http://127.0.0.1:9292'
ROUTES = {'cache':'qwen4-35b-a3b*swift-iq3-xxs-mtp4-1slot*1m',
          'edit':'qwen4-35b-a3b*swift-iq3-xxs-dflash2-shadow-1slot*1m'}
class DirectOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a): raise RuntimeError('Шлюз предложил перенаправление. Запрос отменён.')
client = urllib.request.build_opener(urllib.request.ProxyHandler({}), DirectOnly)

def get(path):
    with client.open(BASE+path,timeout=6) as f:
        return json.load(f)

def query(model,messages,limit,show=True):
    data=dict(model=model,messages=messages,temperature=0,max_tokens=limit,stream=True,
              stream_options={'include_usage':True},reasoning_effort='off')
    request=urllib.request.Request(BASE+'/v1/chat/completions',json.dumps(data,ensure_ascii=False).encode(),{'Content-Type':'application/json'})
    started=time.perf_counter()
    first=None
    usage,timings={},{}
    answer=''
    progress=0
    finish=None
    done=False
    with client.open(request,timeout=180) as response:
        for buf in response:
            if not buf.startswith(b'data:'): continue
            line=buf[5:].strip()
            if line==b'[DONE]':
                done=True
                break
            if not line: continue
            event=json.loads(line)
            if event.get('error'): raise RuntimeError('Движок сообщил об ошибке в потоке.')
            usage.update(event.get('usage') or {})
            timings.update(event.get('timings') or {})
            for ch in event.get('choices') or []:
                finish=ch.get('finish_reason') or finish
                part=(ch.get('delta') or {}).get('content') or ''
                if part and first is None:
                    first=time.perf_counter()-started
                    if show: print('Первый текст через %.2f с'%first,flush=True)
                answer+=part
                if show and limit>1000 and len(answer)-progress>=1200:
                    progress=len(answer)
                    print('Получено строк',answer.count('\n'),end='\r',flush=True)
    if progress: print()
    elapsed=time.perf_counter()-started
    if not done or not answer or finish!='stop':
        raise RuntimeError(f'Ответ не завершён штатно. Причина {finish}, DONE={done}.')
    if show:
        cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',timings.get('cache_n','нет данных'))
        print('Весь запрос %.2f с'%elapsed,'   Токенов на входе',usage.get('prompt_tokens','?'),'   Из кэша',cached)
        if 'predicted_per_second' in timings: print('Генерация по данным движка',timings['predicted_per_second'],'токена/с')
    else: print('Прогрев завершён за %.2f с'%elapsed)
    return answer

def ask(text):return {'role':'user','content':text}
def cache(model):
    codes=[secrets.token_hex(3).upper() for i in range(1001)]
    doc='Реестр '+secrets.token_hex(5)+'\n'+'\n'.join(f'Заявка {i} имеет код {codes[i]}.' for i in range(1,1001))
    thread=[]
    for n in [417,812]:
        prompt=f'Какой код у заявки {n}? Ответь только кодом без пояснений.'
        print('\n'+prompt,flush=True)
        thread.append(ask((doc+'\n\n' if not thread else '')+prompt))
        out=query(model,thread,96)
        thread.append({'role':'assistant','content':out})
        print('Эталон',codes[n],'  Ответ',repr(out.strip()[:80]),'  Совпало' if codes[n]==out.strip() else '  Не совпало')

def edit(model,recording=None):
    payload=json.loads(Path(__file__).with_name('code-edit.json').read_text(encoding='utf-8'))
    src=payload['messages'][0]['content'].split('```python\n',1)[1].rsplit('\n```',1)[0]
    old='return actual == expected'
    if src.count(old)!=1: raise RuntimeError('Проверьте исходное задание.')
    goal=src.replace(old,old+'  # edited by test').strip()
    print('\nМеняем одну строку из',len(src.splitlines()),'и возвращаем весь файл.',flush=True)
    if recording:
        t=recording['timings']
        print('Сохранённый прогон 15.12.2026    '+recording['profile'])
        print('Чтение %.2f с    Генерация %.2f с    Всего %.2f с' % (t['prompt_ms']/1000,t['predicted_ms']/1000,recording['total_s']))
        print(t['predicted_n'],'токенов со скоростью',t['predicted_per_second'],'токена/с')
        out=recording['answer'].strip()
    else:
        out=query(model,payload['messages'],payload['max_tokens']).strip()
    fenced=out.startswith('```python\n') and out.endswith('\n```')
    code=out.removeprefix('```python').removesuffix('```').strip()
    if code==goal and fenced: print('Совпало. Изменилась только нужная строка.\n   '+old+'  # edited by test')
    elif code==goal: print('Код совпал, но формат блока отличается.')
    else:print('Ответ отличается от эталона. Файл не изменён.')

def run(mode, switch, interactive=False):
    if mode=='replay':
        print('Архив результатов. Модели не запускаются.')
        for record in json.loads(Path(__file__).with_name('recorded.json').read_text(encoding='utf-8')):
            edit(None,record)
        return
    ids={m['id'] for m in get('/v1/models')['data']}
    running=get('/running')['running']
    active=[m.get('model',m.get('id',m.get('name','?'))) if isinstance(m,dict) else str(m) for m in running]
    print('Загруженные модели',active or 'отсутствуют')
    for key,route in ROUTES.items():print(key,route,'есть в списке' if route in ids else 'нет в списке')
    if mode=='check':return
    route=ROUTES[mode]
    if route not in ids: raise RuntimeError('У этого шлюза нет нужного профиля.')
    if any(m!=route for m in active) and not switch:
        if not interactive:
            raise RuntimeError('Загружен другой профиль. Только на свободном стенде повторите с --switch.')
        print('Смена модели может прервать запрос другого пользователя.')
        if input('Стенд свободен? Для переключения введите «да» или нажмите Enter для отмены. ').strip().lower() not in ('да','yes','y'):
            print('Переключение отменено.')
            return
    print('Прогрев модели. Этот запрос считаем отдельно.',flush=True)
    query(route,[ask('Сколько будет 17 + 25? Ответь только числом.')],64,False)
    (cache if mode=='cache' else edit)(route)

MODES = {'1': 'check', '2': 'replay', '3': 'cache', '4': 'edit'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=list(MODES.values()),
                        help='Без параметров откроется меню')
    parser.add_argument('--switch', action='store_true', help='Разрешить смену модели на свободном стенде')
    args = parser.parse_args()
    if args.mode:
        return run(args.mode, args.switch)
    while True:
        print("\nЛокальные языковые модели   /   Александр\n"
              "  1  Проверить llama-swap без загрузки модели\n"
              "  2  Сравнить два сохранённых ответа без подключения к серверу\n"
              "  3  Задать два вопроса по документу (Swift MTP4, живой запуск)\n"
              "  4  Изменить одну строку файла (Swift DFlash2, живой запуск)\n"
              "  0  Выход")
        try:
            choice = input("Выберите пункт [0–4] > ").lstrip("\ufeff").strip().lower()
            if choice in ('0','q','exit','выход'):
                return
            mode = MODES.get(choice, choice)
            if mode not in MODES.values():
                print('Введите номер от 0 до 4.')
                continue
            run(mode, args.switch, interactive=True)
        except EOFError:
            print()
            return
        except (OSError,ValueError,RuntimeError,KeyError) as e:
            print('Не удалось завершить показ.', e)
            print('Для показа без сервера выберите пункт 2.')

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,RuntimeError,KeyError) as e:
        print('Демонстрация остановлена.',e,'\nСохранённые результаты есть на слайдах 15 и 20.')
        sys.exit(1)
    except KeyboardInterrupt:
        print('Показ остановлен.')
        sys.exit(130)

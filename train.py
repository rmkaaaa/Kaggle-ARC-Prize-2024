from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from scipy.ndimage import label
from collections import Counter
# %% Read the public split | Загрузка открытых задач
def load(split):
    tasks = {p.stem:json.loads(p.read_text()) for p in sorted(Path('data',split).glob('*.json'))}
    assert len(tasks)==400
    return tasks
train = load('training')
# %% Check color and shape constraints | Проверка цвета и размеров
def grid(x):
    a = np.asarray(x)
    assert a.ndim==2 and min(a.shape)>0 and max(a.shape)<=30
    assert np.issubdtype(a.dtype,np.integer) and 0<=a.min()<=a.max()<=9
    return a
for task in train.values():
    for pair in task['train']+task['test']:
        for x in pair.values():
            grid(x)
print(Counter(len(t['train']) for t in train.values()))
# %% Separate demonstrations and queries | Отделение примеров от запросов
def unpack(task):
    demos = [(grid(p['input']),grid(p['output'])) for p in task['train']]
    queries = [grid(p['input']) for p in task['test']]
    return demos,queries
cases = {key:unpack(t) for key,t in train.items()}
# %% Match every demonstration | Проверка всех примеров
def apply(rule,case):
    demos,queries = case
    for a,b in demos:
        pred = rule(a)
        if pred is None or not np.array_equal(pred,b):
            return []
    return [rule(x) for x in queries]
# %% Keep two distinct grids | Отбор двух разных сеток
def collect(bins,candidates):
    for choices,p in zip(bins,candidates):
        if p is None or p.ndim!=2 or min(p.shape)<1 or max(p.shape)>30:
            continue
        if len(choices)<2 and not any(np.array_equal(p,v) for v in choices):
            choices.append(p)

def empty(case):
    return [[] for x in case[1]]
# %% Require exact matches across queries | Точное совпадение всех ответов
def solved(bins,task):
    return all(any(np.array_equal(x,pair['output']) for x in choices)
               for choices,pair in zip(bins,task['test']))

rules = {}
bins = {k:empty(v) for k,v in cases.items()}
hits = set()
def register(name,rule):
    rules[name] = rule
    matched = 0
    for k,case in cases.items():
        if all(len(x)==2 for x in bins[k]):
            continue
        result = apply(rule,case)
        if result:
            matched += 1
            collect(bins[k],result)
            if solved(bins[k],train[k]):
                hits.add(k)
    log(name,len(hits))
    print('Matched unsaturated tasks',matched)
# %% Infer a palette from demonstrations | Подбор замены цветов
def recolor(case,op):
    mapping = {}
    for a,b in case[0]:
        x = op(a)
        if x is None or x.shape!=b.shape:
            return []
        for i,j in zip(x.flat,b.flat):
            if mapping.setdefault(i,j)!=j:
                return []
    table = np.array([mapping.get(i,i) for i in range(10)])
    return [table[op(a)] if op(a) is not None else None for a in case[1]]
# %% Crop to occupied cells | Обрезка по непустым клеткам
def crop(a,mask):
    y,x = np.where(mask)
    if len(y):
        return a[y.min():y.max()+1,x.min():x.max()+1]

def trim(a):
    return crop(a,a!=0)
# %% Extract connected components | Выделение связных областей
def component(a,largest=True,diagonal=False,isolated=False):
    ids,n = label(a!=0,structure=np.ones((3,3)) if diagonal else None)
    if n:
        sizes = np.bincount(ids.ravel())[1:]
        mask = ids==(1+(np.argmax(sizes) if largest else np.argmin(sizes)))
        return crop(np.where(mask,a,0) if isolated else a,mask)
# %% Rank colors by frequency | Частоты цветов
def color(a,major,nonzero):
    vals,counts = np.unique(a[a!=0] if nonzero else a,return_counts=True)
    if len(vals):
        return vals[np.argmax(counts) if major else np.argmin(counts)]

def select(a,major,nonzero,mode):
    c = color(a,major,nonzero)
    if c is None:
        return None
    if mode=='pixel':
        return np.array([[c]])
    if mode=='box':
        return crop(a,a==c)
    return np.where(a==c,a,0)
# %% Remove consecutive repeats | Удаление повторяющихся полос
def compress(a):
    y = np.r_[True,np.any(a[1:]!=a[:-1],axis=1)]
    x = np.r_[True,np.any(a[:,1:]!=a[:,:-1],axis=0)]
    return a[y][:,x]
# %% Compose compatible operations | Комбинация преобразований
def chain(first,second):
    def transform(x):
        z = first(x)
        return None if z is None else second(z)
    return transform
# %% Overlay two panels | Наложение половин
def panels(a,axis,kind,c):
    x = a if axis==0 else a.T
    h = len(x)//2
    if not h:
        return None
    left,right = x[:h]!=0,x[-h:]!=0
    active = {'and':left&right,'or':left|right,'xor':left^right,'blank':~(left|right)}[kind]
    return (active if axis==0 else active.T).astype(int)*c
# %% Try identity | Проверка — исходная сетка
register('identity',lambda a:a)
# %% Try left right | Проверка — зеркало слева направо
register('left_right',np.fliplr)
# %% Try up down | Проверка — зеркало сверху вниз
register('up_down',np.flipud)
# %% Try transpose | Проверка — транспонирование
register('transpose',np.transpose)
# %% Try rotate90 | Проверка — поворот 90°
register('rotate90',np.rot90)
# %% Try rotate180 | Проверка — поворот 180°
register('rotate180',lambda a:np.rot90(a,2))
# %% Try rotate270 | Проверка — поворот 270°
register('rotate270',lambda a:np.rot90(a,3))
# %% Try secondary | Проверка — побочная диагональ
register('secondary',lambda a:np.rot90(a.T,2))
# %% Try trim | Проверка — обрезка
register('trim',trim)
# %% Try compress | Проверка — сжатие
register('compress',compress)
# %% Try tile 2 2 | Проверка — мозаика 2×2
register('tile_2_2',lambda a:np.tile(a,(2,2)))
# %% Try scale 2 2 | Проверка — масштаб 2×2
register('scale_2_2',lambda a:a.repeat(2,0).repeat(2,1))
# %% Try tile 2 1 | Проверка — мозаика 2×1
register('tile_2_1',lambda a:np.tile(a,(2,1)))
# %% Try scale 2 1 | Проверка — масштаб 2×1
register('scale_2_1',lambda a:a.repeat(2,0).repeat(1,1))
# %% Try tile 1 2 | Проверка — мозаика 1×2
register('tile_1_2',lambda a:np.tile(a,(1,2)))
# %% Try scale 1 2 | Проверка — масштаб 1×2
register('scale_1_2',lambda a:a.repeat(1,0).repeat(2,1))
# %% Try tile 3 3 | Проверка — мозаика 3×3
register('tile_3_3',lambda a:np.tile(a,(3,3)))
# %% Try scale 3 3 | Проверка — масштаб 3×3
register('scale_3_3',lambda a:a.repeat(3,0).repeat(3,1))
# %% Try tile 3 1 | Проверка — мозаика 3×1
register('tile_3_1',lambda a:np.tile(a,(3,1)))
# %% Try scale 3 1 | Проверка — масштаб 3×1
register('scale_3_1',lambda a:a.repeat(3,0).repeat(1,1))
# %% Try tile 1 3 | Проверка — мозаика 1×3
register('tile_1_3',lambda a:np.tile(a,(1,3)))
# %% Try scale 1 3 | Проверка — масштаб 1×3
register('scale_1_3',lambda a:a.repeat(1,0).repeat(3,1))
# %% Try tile 4 4 | Проверка — мозаика 4×4
register('tile_4_4',lambda a:np.tile(a,(4,4)))
# %% Try scale 4 4 | Проверка — масштаб 4×4
register('scale_4_4',lambda a:a.repeat(4,0).repeat(4,1))
# %% Try tile 4 1 | Проверка — мозаика 4×1
register('tile_4_1',lambda a:np.tile(a,(4,1)))
# %% Try scale 4 1 | Проверка — масштаб 4×1
register('scale_4_1',lambda a:a.repeat(4,0).repeat(1,1))
# %% Try tile 1 4 | Проверка — мозаика 1×4
register('tile_1_4',lambda a:np.tile(a,(1,4)))
# %% Try scale 1 4 | Проверка — масштаб 1×4
register('scale_1_4',lambda a:a.repeat(1,0).repeat(4,1))
# %% Try smallest 4 box | Проверка — малая область, 4 соседей, рамка
register('smallest_4_box',lambda a:component(a,0,0,0))
# %% Try smallest 4 isolated | Проверка — малая область, 4 соседей, маска
register('smallest_4_isolated',lambda a:component(a,0,0,1))
# %% Try smallest 8 box | Проверка — малая область, 8 соседей, рамка
register('smallest_8_box',lambda a:component(a,0,1,0))
# %% Try smallest 8 isolated | Проверка — малая область, 8 соседей, маска
register('smallest_8_isolated',lambda a:component(a,0,1,1))
# %% Try largest 4 box | Проверка — крупная область, 4 соседей, рамка
register('largest_4_box',lambda a:component(a,1,0,0))
# %% Try largest 4 isolated | Проверка — крупная область, 4 соседей, маска
register('largest_4_isolated',lambda a:component(a,1,0,1))
# %% Try largest 8 box | Проверка — крупная область, 8 соседей, рамка
register('largest_8_box',lambda a:component(a,1,1,0))
# %% Try largest 8 isolated | Проверка — крупная область, 8 соседей, маска
register('largest_8_isolated',lambda a:component(a,1,1,1))
# %% Try rare all pixel | Проверка — редкий с нулём пиксель
register('rare_all_pixel',lambda a:select(a,0,0,'pixel'))
# %% Try rare all box | Проверка — редкий с нулём рамка
register('rare_all_box',lambda a:select(a,0,0,'box'))
# %% Try rare all mask | Проверка — редкий с нулём маска
register('rare_all_mask',lambda a:select(a,0,0,'mask'))
# %% Try rare ink pixel | Проверка — редкий без нуля пиксель
register('rare_ink_pixel',lambda a:select(a,0,1,'pixel'))
# %% Try rare ink box | Проверка — редкий без нуля рамка
register('rare_ink_box',lambda a:select(a,0,1,'box'))
# %% Try rare ink mask | Проверка — редкий без нуля маска
register('rare_ink_mask',lambda a:select(a,0,1,'mask'))
# %% Try major all pixel | Проверка — частый с нулём пиксель
register('major_all_pixel',lambda a:select(a,1,0,'pixel'))
# %% Try major all box | Проверка — частый с нулём рамка
register('major_all_box',lambda a:select(a,1,0,'box'))
# %% Try major all mask | Проверка — частый с нулём маска
register('major_all_mask',lambda a:select(a,1,0,'mask'))
# %% Try major ink pixel | Проверка — частый без нуля пиксель
register('major_ink_pixel',lambda a:select(a,1,1,'pixel'))
# %% Try major ink box | Проверка — частый без нуля рамка
register('major_ink_box',lambda a:select(a,1,1,'box'))
# %% Try major ink mask | Проверка — частый без нуля маска
register('major_ink_mask',lambda a:select(a,1,1,'mask'))
# %% Try crop color 1 | Проверка — рамка цвета 1
register('crop_color_1',lambda a:crop(a,a==1))
# %% Try paint 1 | Проверка — заливка объектов 1
register('paint_1',lambda a:(a!=0).astype(int)*1)
# %% Try crop color 2 | Проверка — рамка цвета 2
register('crop_color_2',lambda a:crop(a,a==2))
# %% Try paint 2 | Проверка — заливка объектов 2
register('paint_2',lambda a:(a!=0).astype(int)*2)
# %% Try crop color 3 | Проверка — рамка цвета 3
register('crop_color_3',lambda a:crop(a,a==3))
# %% Try paint 3 | Проверка — заливка объектов 3
register('paint_3',lambda a:(a!=0).astype(int)*3)
# %% Try crop color 4 | Проверка — рамка цвета 4
register('crop_color_4',lambda a:crop(a,a==4))
# %% Try paint 4 | Проверка — заливка объектов 4
register('paint_4',lambda a:(a!=0).astype(int)*4)
# %% Try crop color 5 | Проверка — рамка цвета 5
register('crop_color_5',lambda a:crop(a,a==5))
# %% Try paint 5 | Проверка — заливка объектов 5
register('paint_5',lambda a:(a!=0).astype(int)*5)
# %% Try crop color 6 | Проверка — рамка цвета 6
register('crop_color_6',lambda a:crop(a,a==6))
# %% Try paint 6 | Проверка — заливка объектов 6
register('paint_6',lambda a:(a!=0).astype(int)*6)
# %% Try crop color 7 | Проверка — рамка цвета 7
register('crop_color_7',lambda a:crop(a,a==7))
# %% Try paint 7 | Проверка — заливка объектов 7
register('paint_7',lambda a:(a!=0).astype(int)*7)
# %% Try crop color 8 | Проверка — рамка цвета 8
register('crop_color_8',lambda a:crop(a,a==8))
# %% Try paint 8 | Проверка — заливка объектов 8
register('paint_8',lambda a:(a!=0).astype(int)*8)
# %% Try crop color 9 | Проверка — рамка цвета 9
register('crop_color_9',lambda a:crop(a,a==9))
# %% Try paint 9 | Проверка — заливка объектов 9
register('paint_9',lambda a:(a!=0).astype(int)*9)
# %% Try or axis0 color1 | Проверка — вертикаль, объединение, цвет 1
register('or_axis0_color1',lambda a:panels(a,0,'or',1))
# %% Try or axis0 color2 | Проверка — вертикаль, объединение, цвет 2
register('or_axis0_color2',lambda a:panels(a,0,'or',2))
# %% Try or axis0 color3 | Проверка — вертикаль, объединение, цвет 3
register('or_axis0_color3',lambda a:panels(a,0,'or',3))
# %% Try or axis0 color4 | Проверка — вертикаль, объединение, цвет 4
register('or_axis0_color4',lambda a:panels(a,0,'or',4))
# %% Try or axis0 color5 | Проверка — вертикаль, объединение, цвет 5
register('or_axis0_color5',lambda a:panels(a,0,'or',5))
# %% Try or axis0 color6 | Проверка — вертикаль, объединение, цвет 6
register('or_axis0_color6',lambda a:panels(a,0,'or',6))
# %% Try or axis0 color7 | Проверка — вертикаль, объединение, цвет 7
register('or_axis0_color7',lambda a:panels(a,0,'or',7))
# %% Try or axis0 color8 | Проверка — вертикаль, объединение, цвет 8
register('or_axis0_color8',lambda a:panels(a,0,'or',8))
# %% Try or axis0 color9 | Проверка — вертикаль, объединение, цвет 9
register('or_axis0_color9',lambda a:panels(a,0,'or',9))
# %% Try and axis0 color1 | Проверка — вертикаль, пересечение, цвет 1
register('and_axis0_color1',lambda a:panels(a,0,'and',1))
# %% Try and axis0 color2 | Проверка — вертикаль, пересечение, цвет 2
register('and_axis0_color2',lambda a:panels(a,0,'and',2))
# %% Try and axis0 color3 | Проверка — вертикаль, пересечение, цвет 3
register('and_axis0_color3',lambda a:panels(a,0,'and',3))
# %% Try and axis0 color4 | Проверка — вертикаль, пересечение, цвет 4
register('and_axis0_color4',lambda a:panels(a,0,'and',4))
# %% Try and axis0 color5 | Проверка — вертикаль, пересечение, цвет 5
register('and_axis0_color5',lambda a:panels(a,0,'and',5))
# %% Try and axis0 color6 | Проверка — вертикаль, пересечение, цвет 6
register('and_axis0_color6',lambda a:panels(a,0,'and',6))
# %% Try and axis0 color7 | Проверка — вертикаль, пересечение, цвет 7
register('and_axis0_color7',lambda a:panels(a,0,'and',7))
# %% Try and axis0 color8 | Проверка — вертикаль, пересечение, цвет 8
register('and_axis0_color8',lambda a:panels(a,0,'and',8))
# %% Try and axis0 color9 | Проверка — вертикаль, пересечение, цвет 9
register('and_axis0_color9',lambda a:panels(a,0,'and',9))
# %% Try xor axis0 color1 | Проверка — вертикаль, разность, цвет 1
register('xor_axis0_color1',lambda a:panels(a,0,'xor',1))
# %% Try xor axis0 color2 | Проверка — вертикаль, разность, цвет 2
register('xor_axis0_color2',lambda a:panels(a,0,'xor',2))
# %% Try xor axis0 color3 | Проверка — вертикаль, разность, цвет 3
register('xor_axis0_color3',lambda a:panels(a,0,'xor',3))
# %% Try xor axis0 color4 | Проверка — вертикаль, разность, цвет 4
register('xor_axis0_color4',lambda a:panels(a,0,'xor',4))
# %% Try xor axis0 color5 | Проверка — вертикаль, разность, цвет 5
register('xor_axis0_color5',lambda a:panels(a,0,'xor',5))
# %% Try xor axis0 color6 | Проверка — вертикаль, разность, цвет 6
register('xor_axis0_color6',lambda a:panels(a,0,'xor',6))
# %% Try xor axis0 color7 | Проверка — вертикаль, разность, цвет 7
register('xor_axis0_color7',lambda a:panels(a,0,'xor',7))
# %% Try xor axis0 color8 | Проверка — вертикаль, разность, цвет 8
register('xor_axis0_color8',lambda a:panels(a,0,'xor',8))
# %% Try xor axis0 color9 | Проверка — вертикаль, разность, цвет 9
register('xor_axis0_color9',lambda a:panels(a,0,'xor',9))
# %% Try blank axis0 color1 | Проверка — вертикаль, пустота, цвет 1
register('blank_axis0_color1',lambda a:panels(a,0,'blank',1))
# %% Try blank axis0 color2 | Проверка — вертикаль, пустота, цвет 2
register('blank_axis0_color2',lambda a:panels(a,0,'blank',2))
# %% Try blank axis0 color3 | Проверка — вертикаль, пустота, цвет 3
register('blank_axis0_color3',lambda a:panels(a,0,'blank',3))
# %% Try blank axis0 color4 | Проверка — вертикаль, пустота, цвет 4
register('blank_axis0_color4',lambda a:panels(a,0,'blank',4))
# %% Try blank axis0 color5 | Проверка — вертикаль, пустота, цвет 5
register('blank_axis0_color5',lambda a:panels(a,0,'blank',5))
# %% Try blank axis0 color6 | Проверка — вертикаль, пустота, цвет 6
register('blank_axis0_color6',lambda a:panels(a,0,'blank',6))
# %% Try blank axis0 color7 | Проверка — вертикаль, пустота, цвет 7
register('blank_axis0_color7',lambda a:panels(a,0,'blank',7))
# %% Try blank axis0 color8 | Проверка — вертикаль, пустота, цвет 8
register('blank_axis0_color8',lambda a:panels(a,0,'blank',8))
# %% Try blank axis0 color9 | Проверка — вертикаль, пустота, цвет 9
register('blank_axis0_color9',lambda a:panels(a,0,'blank',9))
# %% Try or axis1 color1 | Проверка — горизонталь, объединение, цвет 1
register('or_axis1_color1',lambda a:panels(a,1,'or',1))
# %% Try or axis1 color2 | Проверка — горизонталь, объединение, цвет 2
register('or_axis1_color2',lambda a:panels(a,1,'or',2))
# %% Try or axis1 color3 | Проверка — горизонталь, объединение, цвет 3
register('or_axis1_color3',lambda a:panels(a,1,'or',3))
# %% Try or axis1 color4 | Проверка — горизонталь, объединение, цвет 4
register('or_axis1_color4',lambda a:panels(a,1,'or',4))
# %% Try or axis1 color5 | Проверка — горизонталь, объединение, цвет 5
register('or_axis1_color5',lambda a:panels(a,1,'or',5))
# %% Try or axis1 color6 | Проверка — горизонталь, объединение, цвет 6
register('or_axis1_color6',lambda a:panels(a,1,'or',6))
# %% Try or axis1 color7 | Проверка — горизонталь, объединение, цвет 7
register('or_axis1_color7',lambda a:panels(a,1,'or',7))
# %% Try or axis1 color8 | Проверка — горизонталь, объединение, цвет 8
register('or_axis1_color8',lambda a:panels(a,1,'or',8))
# %% Try or axis1 color9 | Проверка — горизонталь, объединение, цвет 9
register('or_axis1_color9',lambda a:panels(a,1,'or',9))
# %% Try and axis1 color1 | Проверка — горизонталь, пересечение, цвет 1
register('and_axis1_color1',lambda a:panels(a,1,'and',1))
# %% Try and axis1 color2 | Проверка — горизонталь, пересечение, цвет 2
register('and_axis1_color2',lambda a:panels(a,1,'and',2))
# %% Try and axis1 color3 | Проверка — горизонталь, пересечение, цвет 3
register('and_axis1_color3',lambda a:panels(a,1,'and',3))
# %% Try and axis1 color4 | Проверка — горизонталь, пересечение, цвет 4
register('and_axis1_color4',lambda a:panels(a,1,'and',4))
# %% Try and axis1 color5 | Проверка — горизонталь, пересечение, цвет 5
register('and_axis1_color5',lambda a:panels(a,1,'and',5))
# %% Try and axis1 color6 | Проверка — горизонталь, пересечение, цвет 6
register('and_axis1_color6',lambda a:panels(a,1,'and',6))
# %% Try and axis1 color7 | Проверка — горизонталь, пересечение, цвет 7
register('and_axis1_color7',lambda a:panels(a,1,'and',7))
# %% Try and axis1 color8 | Проверка — горизонталь, пересечение, цвет 8
register('and_axis1_color8',lambda a:panels(a,1,'and',8))
# %% Try and axis1 color9 | Проверка — горизонталь, пересечение, цвет 9
register('and_axis1_color9',lambda a:panels(a,1,'and',9))
# %% Try xor axis1 color1 | Проверка — горизонталь, разность, цвет 1
register('xor_axis1_color1',lambda a:panels(a,1,'xor',1))
# %% Try xor axis1 color2 | Проверка — горизонталь, разность, цвет 2
register('xor_axis1_color2',lambda a:panels(a,1,'xor',2))
# %% Try xor axis1 color3 | Проверка — горизонталь, разность, цвет 3
register('xor_axis1_color3',lambda a:panels(a,1,'xor',3))
# %% Try xor axis1 color4 | Проверка — горизонталь, разность, цвет 4
register('xor_axis1_color4',lambda a:panels(a,1,'xor',4))
# %% Try xor axis1 color5 | Проверка — горизонталь, разность, цвет 5
register('xor_axis1_color5',lambda a:panels(a,1,'xor',5))
# %% Try xor axis1 color6 | Проверка — горизонталь, разность, цвет 6
register('xor_axis1_color6',lambda a:panels(a,1,'xor',6))
# %% Try xor axis1 color7 | Проверка — горизонталь, разность, цвет 7
register('xor_axis1_color7',lambda a:panels(a,1,'xor',7))
# %% Try xor axis1 color8 | Проверка — горизонталь, разность, цвет 8
register('xor_axis1_color8',lambda a:panels(a,1,'xor',8))
# %% Try xor axis1 color9 | Проверка — горизонталь, разность, цвет 9
register('xor_axis1_color9',lambda a:panels(a,1,'xor',9))
# %% Try blank axis1 color1 | Проверка — горизонталь, пустота, цвет 1
register('blank_axis1_color1',lambda a:panels(a,1,'blank',1))
# %% Try blank axis1 color2 | Проверка — горизонталь, пустота, цвет 2
register('blank_axis1_color2',lambda a:panels(a,1,'blank',2))
# %% Try blank axis1 color3 | Проверка — горизонталь, пустота, цвет 3
register('blank_axis1_color3',lambda a:panels(a,1,'blank',3))
# %% Try blank axis1 color4 | Проверка — горизонталь, пустота, цвет 4
register('blank_axis1_color4',lambda a:panels(a,1,'blank',4))
# %% Try blank axis1 color5 | Проверка — горизонталь, пустота, цвет 5
register('blank_axis1_color5',lambda a:panels(a,1,'blank',5))
# %% Try blank axis1 color6 | Проверка — горизонталь, пустота, цвет 6
register('blank_axis1_color6',lambda a:panels(a,1,'blank',6))
# %% Try blank axis1 color7 | Проверка — горизонталь, пустота, цвет 7
register('blank_axis1_color7',lambda a:panels(a,1,'blank',7))
# %% Try blank axis1 color8 | Проверка — горизонталь, пустота, цвет 8
register('blank_axis1_color8',lambda a:panels(a,1,'blank',8))
# %% Try blank axis1 color9 | Проверка — горизонталь, пустота, цвет 9
register('blank_axis1_color9',lambda a:panels(a,1,'blank',9))
# %% Try trim then left right | Проверка — trim и left_right
register('trim_then_left_right',chain(rules['trim'],rules['left_right']))
# %% Try trim then up down | Проверка — trim и up_down
register('trim_then_up_down',chain(rules['trim'],rules['up_down']))
# %% Try trim then transpose | Проверка — trim и transpose
register('trim_then_transpose',chain(rules['trim'],rules['transpose']))
# %% Try trim then rotate90 | Проверка — trim и rotate90
register('trim_then_rotate90',chain(rules['trim'],rules['rotate90']))
# %% Try trim then rotate180 | Проверка — trim и rotate180
register('trim_then_rotate180',chain(rules['trim'],rules['rotate180']))
# %% Try trim then rotate270 | Проверка — trim и rotate270
register('trim_then_rotate270',chain(rules['trim'],rules['rotate270']))
# %% Try trim then secondary | Проверка — trim и secondary
register('trim_then_secondary',chain(rules['trim'],rules['secondary']))
# %% Try compress then left right | Проверка — compress и left_right
register('compress_then_left_right',chain(rules['compress'],rules['left_right']))
# %% Try compress then up down | Проверка — compress и up_down
register('compress_then_up_down',chain(rules['compress'],rules['up_down']))
# %% Try compress then transpose | Проверка — compress и transpose
register('compress_then_transpose',chain(rules['compress'],rules['transpose']))
# %% Try compress then rotate90 | Проверка — compress и rotate90
register('compress_then_rotate90',chain(rules['compress'],rules['rotate90']))
# %% Try compress then rotate180 | Проверка — compress и rotate180
register('compress_then_rotate180',chain(rules['compress'],rules['rotate180']))
# %% Try compress then rotate270 | Проверка — compress и rotate270
register('compress_then_rotate270',chain(rules['compress'],rules['rotate270']))
# %% Try compress then secondary | Проверка — compress и secondary
register('compress_then_secondary',chain(rules['compress'],rules['secondary']))
# %% Try largest 4 box then left right | Проверка — largest_4_box и left_right
register('largest_4_box_then_left_right',chain(rules['largest_4_box'],rules['left_right']))
# %% Try largest 4 box then up down | Проверка — largest_4_box и up_down
register('largest_4_box_then_up_down',chain(rules['largest_4_box'],rules['up_down']))
# %% Try largest 4 box then transpose | Проверка — largest_4_box и transpose
register('largest_4_box_then_transpose',chain(rules['largest_4_box'],rules['transpose']))
# %% Try largest 4 box then rotate90 | Проверка — largest_4_box и rotate90
register('largest_4_box_then_rotate90',chain(rules['largest_4_box'],rules['rotate90']))
# %% Try largest 4 box then rotate180 | Проверка — largest_4_box и rotate180
register('largest_4_box_then_rotate180',chain(rules['largest_4_box'],rules['rotate180']))
# %% Try largest 4 box then rotate270 | Проверка — largest_4_box и rotate270
register('largest_4_box_then_rotate270',chain(rules['largest_4_box'],rules['rotate270']))
# %% Try largest 4 box then secondary | Проверка — largest_4_box и secondary
register('largest_4_box_then_secondary',chain(rules['largest_4_box'],rules['secondary']))
# %% Try smallest 4 box then left right | Проверка — smallest_4_box и left_right
register('smallest_4_box_then_left_right',chain(rules['smallest_4_box'],rules['left_right']))
# %% Try smallest 4 box then up down | Проверка — smallest_4_box и up_down
register('smallest_4_box_then_up_down',chain(rules['smallest_4_box'],rules['up_down']))
# %% Try smallest 4 box then transpose | Проверка — smallest_4_box и transpose
register('smallest_4_box_then_transpose',chain(rules['smallest_4_box'],rules['transpose']))
# %% Try smallest 4 box then rotate90 | Проверка — smallest_4_box и rotate90
register('smallest_4_box_then_rotate90',chain(rules['smallest_4_box'],rules['rotate90']))
# %% Try smallest 4 box then rotate180 | Проверка — smallest_4_box и rotate180
register('smallest_4_box_then_rotate180',chain(rules['smallest_4_box'],rules['rotate180']))
# %% Try smallest 4 box then rotate270 | Проверка — smallest_4_box и rotate270
register('smallest_4_box_then_rotate270',chain(rules['smallest_4_box'],rules['rotate270']))
# %% Try smallest 4 box then secondary | Проверка — smallest_4_box и secondary
register('smallest_4_box_then_secondary',chain(rules['smallest_4_box'],rules['secondary']))
# %% Try major ink box then left right | Проверка — major_ink_box и left_right
register('major_ink_box_then_left_right',chain(rules['major_ink_box'],rules['left_right']))
# %% Try major ink box then up down | Проверка — major_ink_box и up_down
register('major_ink_box_then_up_down',chain(rules['major_ink_box'],rules['up_down']))
# %% Try major ink box then transpose | Проверка — major_ink_box и transpose
register('major_ink_box_then_transpose',chain(rules['major_ink_box'],rules['transpose']))
# %% Try major ink box then rotate90 | Проверка — major_ink_box и rotate90
register('major_ink_box_then_rotate90',chain(rules['major_ink_box'],rules['rotate90']))
# %% Try major ink box then rotate180 | Проверка — major_ink_box и rotate180
register('major_ink_box_then_rotate180',chain(rules['major_ink_box'],rules['rotate180']))
# %% Try major ink box then rotate270 | Проверка — major_ink_box и rotate270
register('major_ink_box_then_rotate270',chain(rules['major_ink_box'],rules['rotate270']))
# %% Try major ink box then secondary | Проверка — major_ink_box и secondary
register('major_ink_box_then_secondary',chain(rules['major_ink_box'],rules['secondary']))
# %% Try rare ink box then left right | Проверка — rare_ink_box и left_right
register('rare_ink_box_then_left_right',chain(rules['rare_ink_box'],rules['left_right']))
# %% Try rare ink box then up down | Проверка — rare_ink_box и up_down
register('rare_ink_box_then_up_down',chain(rules['rare_ink_box'],rules['up_down']))
# %% Try rare ink box then transpose | Проверка — rare_ink_box и transpose
register('rare_ink_box_then_transpose',chain(rules['rare_ink_box'],rules['transpose']))
# %% Try rare ink box then rotate90 | Проверка — rare_ink_box и rotate90
register('rare_ink_box_then_rotate90',chain(rules['rare_ink_box'],rules['rotate90']))
# %% Try rare ink box then rotate180 | Проверка — rare_ink_box и rotate180
register('rare_ink_box_then_rotate180',chain(rules['rare_ink_box'],rules['rotate180']))
# %% Try rare ink box then rotate270 | Проверка — rare_ink_box и rotate270
register('rare_ink_box_then_rotate270',chain(rules['rare_ink_box'],rules['rotate270']))
# %% Try rare ink box then secondary | Проверка — rare_ink_box и secondary
register('rare_ink_box_then_secondary',chain(rules['rare_ink_box'],rules['secondary']))
# %% Try largest 8 isolated then left right | Проверка — largest_8_isolated и left_right
register('largest_8_isolated_then_left_right',chain(rules['largest_8_isolated'],rules['left_right']))
# %% Try largest 8 isolated then up down | Проверка — largest_8_isolated и up_down
register('largest_8_isolated_then_up_down',chain(rules['largest_8_isolated'],rules['up_down']))
# %% Try largest 8 isolated then transpose | Проверка — largest_8_isolated и transpose
register('largest_8_isolated_then_transpose',chain(rules['largest_8_isolated'],rules['transpose']))
# %% Try largest 8 isolated then rotate90 | Проверка — largest_8_isolated и rotate90
register('largest_8_isolated_then_rotate90',chain(rules['largest_8_isolated'],rules['rotate90']))
# %% Try largest 8 isolated then rotate180 | Проверка — largest_8_isolated и rotate180
register('largest_8_isolated_then_rotate180',chain(rules['largest_8_isolated'],rules['rotate180']))
# %% Try largest 8 isolated then rotate270 | Проверка — largest_8_isolated и rotate270
register('largest_8_isolated_then_rotate270',chain(rules['largest_8_isolated'],rules['rotate270']))
# %% Try largest 8 isolated then secondary | Проверка — largest_8_isolated и secondary
register('largest_8_isolated_then_secondary',chain(rules['largest_8_isolated'],rules['secondary']))
# %% Try smallest 8 isolated then left right | Проверка — smallest_8_isolated и left_right
register('smallest_8_isolated_then_left_right',chain(rules['smallest_8_isolated'],rules['left_right']))
# %% Try smallest 8 isolated then up down | Проверка — smallest_8_isolated и up_down
register('smallest_8_isolated_then_up_down',chain(rules['smallest_8_isolated'],rules['up_down']))
# %% Search learned palettes after fixed rules | Поиск цветовых замен
def palettes(case,choices):
    for op in list(rules.values())[:10]:
        if all(len(x)==2 for x in choices):
            break
        collect(choices,recolor(case,op))

for key,case in cases.items():
    palettes(case,bins[key])
log('palette',sum(solved(bins[k],train[k]) for k in train))
# %% Complete missing attempts | Заполнение недостающих вариантов
def complete(case,choices):
    collect(choices,case[1])
    collect(choices,[np.zeros_like(x) for x in case[1]])
    return [dict(attempt_1=v[0].tolist(),attempt_2=v[-1].tolist()) for v in choices]

for k in train:
    complete(cases[k],bins[k])
log('training',sum(solved(bins[k],train[k]) for k in train))
# %% Freeze the two-attempt solver | Фиксация решателя
def solve(task):
    case = unpack(task)
    choices = empty(case)
    for rule in rules.values():
        if all(len(x)==2 for x in choices):
            break
        collect(choices,apply(rule,case))
    palettes(case,choices)
    return complete(case,choices)
# %% Predict without evaluation answers | Прогноз без эталонов
evaluation = load('evaluation')
output = {k:solve({'train':v['train'],'test':[{'input':p['input']} for p in v['test']]})
          for k,v in evaluation.items()}
(out/'submission.json').write_text(json.dumps(output))
# %% Score the public evaluation split | Оценка на открытой выборке
def exact(k,attempts):
    return all(pair['output'] in list(guesses.values())[:attempts]
               for pair,guesses in zip(evaluation[k]['test'],output[k]))
log('top1',sum(exact(k,1) for k in evaluation))
log('top2',sum(exact(k,2) for k in evaluation))
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))

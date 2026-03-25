import cv2
import argparse
import pandas as pd
from ultralytics import YOLO

# добавил парсер аргументов для запуска main.py и логирование состояний занято свободно для отладки
parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
args = parser.parse_args()

# соотвественно передал путь к видео и переименовал видео убрал пробелы
video = cv2.VideoCapture(args.video)
# проверка на открытие, вообще можно разных проверок напихать. 
if not video.isOpened():
    print("Ошибка открытия видео")
    exit()

model = YOLO("yolov8n.pt") # использую рекомендованную модель, однако использую модель на cpu это медленнее чем на gpu.

# Читаем первый кадр для выбора стола
ret, frame = video.read()
if not ret:
    print("Не удалось прочитать первый кадр")
    exit()

# Выбираем стол мышкой
roi = cv2.selectROI("Select table", frame)
cv2.destroyAllWindows()
video.set(cv2.CAP_PROP_POS_FRAMES, 0) # вернул к началу
# ловим пересечения людей с рамкой 
def intersects(box, roi):
    x1, y1, x2, y2 = box
    rx, ry, rw, rh = roi
    return not (x2 < rx or x1 > rx + rw or y2 < ry or y1 > ry + rh)

# получаем кадры в секунду и размеры
fps = video.get(cv2.CAP_PROP_FPS) or 25 #это очень интересный параметр, opencv иногда артефачит и выдает не корреткный fps.
output_width = 720 
output_height = 480


fourcc = cv2.VideoWriter_fourcc(*"mp4v") # получаю кодек
out = cv2.VideoWriter("output.mp4", fourcc, fps, (output_width, output_height)) # создаю объект

state = "empty"  #один раз перед циклом
events = [] # пустой список, в котором будут храниться все события для стола.
frame_idx = 0 # счетчик кадров

"""
так как видео начинается с пустого стола то непонятно что было до начала видео, сколько он был пустой. 
поэтому я начинаю считать только с момента когда люди были около стола. 
но в контексте видео наверное можно было бы начинать считать с начала видео.
"""
last_empty_time = None
stable_count = 0
stable_required = int(fps * 0.5) #стабилизация когда на долю секунды теряется синхронизация с картинкой
# дальше циклом идем по пока ret True
while True:
    ret, frame = video.read()
    if not ret:
        break
    
    # if cv2.waitKey(25) & 0xFF == 27: # без этого не работаает именно с открытым фото ( по сути услвоие выходf из цикла кнопкой esc/ 
    #     break

    # проверяем людей
    results = model(frame, classes=[0], verbose=False)
    person_table = False

    # Рисуем рамки для всех найденных людей
    for r in results:
        for box in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            if intersects(box, roi):  # пересечение рамок стола и человека
                person_table = True

    # Теперь определяем новое состояние и цвет рамки
    new_state = "occupied" if person_table else "empty"
    color = (0, 255, 0) if new_state == "empty" else (0, 0, 255)

    # Рисуем рамку стола с правильным цветом
    x, y, w, h = roi
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    timestamp = frame_idx / fps # ычисляем время в секундах

    
    """
    фиксирую подход к столу и освобождение.
    вообще может быть я не совсем правильно понял задачу. 
    подход к столу нужен только для сброса состяний потому 
    что сразу после этого идет Стол занят
    """
    if new_state != state:
        stable_count += 1
    else:
        stable_count = 0

    if stable_count >= stable_required:
        if state == "empty" and new_state == "occupied":
            events.append({
                "time": timestamp,
                "event": "Подход к столу",
                "wait_time": None if last_empty_time is None else timestamp - last_empty_time
            })
            events.append({
                "time": timestamp,
                "event": "Стол занят",
                "wait_time": None
            })
        elif state == "occupied" and new_state == "empty":
            events.append({
                "time": timestamp,
                "event": "Стол пустой",
                "wait_time": None
            })
            last_empty_time = timestamp

        state = new_state  # обновляем текущее состояние
        stable_count = 0
    frame_idx += 1
    frame_resized = cv2.resize(frame, (output_width, output_height))
    out.write(frame_resized)



    # cv2.imshow("video", frame)# раскадровка на плеере но в таком случаем к середине ролика комп очень сильно загружается



video.release() # закрываю исходное 
out.release() # закрываю результат 
cv2.destroyAllWindows() # что бы не осталось зависших окон opencv
print("Видео сохранено как output.mp4")

# созда. DataFrame 
df = pd.DataFrame(events)

print("\nВсе события:")
print(df)

# берe только значения времени ожидания
waits = df["wait_time"].dropna()

if len(waits) > 0:
    print("\nСреднее время между гостями:", waits.mean(), "сек")
else:
    print("\nНедостаточно данных для расчета")

# сохраняем CSV
df.to_csv("analytics.csv", index=False)
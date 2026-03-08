"""
Видеостабилизация на основе оптического потока Farneback (упрощённая версия только по трансляции).
Алгоритм:
- Для каждой пары кадров вычисляется плотный поток.
- Глобальное смещение оценивается как медиана векторов потока.
- Строится накопленная траектория (cum_x, cum_y).
- Траектория сглаживается скользящим средним.
- Для каждого кадра вычисляется корректирующий сдвиг и применяется warp.
Добавлены визуализации: график траектории, сравнение до/после, примеры warping-а.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def compute_translation_from_flow(prev_gray, curr_gray, step=10):
    """
    Оценивает глобальное смещение (dx, dy) между двумя кадрами по плотному потоку.
    Используется медиана векторов потока для устойчивости к движущимся объектам.
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    # Берём векторы потока с равномерной сетки
    h, w = flow.shape[:2]
    y, x = np.mgrid[step//2:h:step, step//2:w:step].reshape(2, -1).astype(int)
    fx = flow[y, x, 0]
    fy = flow[y, x, 1]
    dx = np.median(fx)
    dy = np.median(fy)
    return dx, dy

def smooth_trajectory(traj, window=30):
    """
    Сглаживание траектории скользящим средним.
    traj: массив (N, 2) со значениями (x, y)
    Возвращает сглаженный массив той же формы.
    """
    smoothed = np.zeros_like(traj)
    n = len(traj)
    for i in range(n):
        left = max(0, i - window)
        right = min(n, i + window + 1)
        smoothed[i] = np.mean(traj[left:right], axis=0)
    return smoothed

def save_comparison_frames(input_path, output_path, num_examples=4):
    """Сохраняет примеры кадров «до/после» и визуализацию warping-а (наложение сетки)."""
    cap_in = cv2.VideoCapture(input_path)
    cap_out = cv2.VideoCapture(output_path)
    if not cap_in.isOpened() or not cap_out.isOpened():
        print("Не удалось открыть видео для сравнения")
        return
    total_frames = int(cap_in.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total_frames-1, num_examples, dtype=int)

    os.makedirs('figures/warp_examples', exist_ok=True)
    examples = []
    for idx in indices:
        cap_in.set(cv2.CAP_PROP_POS_FRAMES, idx)
        cap_out.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret_in, frame_in = cap_in.read()
        ret_out, frame_out = cap_out.read()
        if not ret_in or not ret_out:
            continue
        h, w = frame_in.shape[:2]

        comparison = np.hstack((frame_in, frame_out))
        cv2.putText(comparison, 'Original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(comparison, 'Stabilized', (w+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        examples.append(comparison)

        # Визуализация warping-а: накладываем сетку на исходный кадр и на стабилизированный
        grid = np.zeros_like(frame_in)
        step = 50
        for i in range(0, w, step):
            cv2.line(grid, (i,0), (i,h), (0,255,0), 1)
        for j in range(0, h, step):
            cv2.line(grid, (0,j), (w,j), (0,255,0), 1)
        # Применяем тот же сдвиг, который был применён к кадру (мы его не сохранили, поэтому оценим приближённо)
        # Вместо точной матрицы используем разность между исходным и стабилизированным кадрами через оптический поток (упрощённо)
        # Но для наглядности просто наложим сетку на исходный кадр и на стабилизированный, чтобы увидеть компенсацию.
        warped_grid = cv2.addWeighted(frame_out, 0.7, grid, 0.3, 0)
        cv2.imwrite(f'figures/warp_examples/warp_{idx}.png', warped_grid)

    if len(examples) >= 2:
        if len(examples) >= 4:
            row1 = np.hstack(examples[:2])
            row2 = np.hstack(examples[2:4])
            collage = np.vstack((row1, row2))
        else:
            collage = np.vstack(examples)
        cv2.imwrite('figures/before_after_collage.png', collage)
        print("Сравнение до/после сохранено в figures/before_after_collage.png")

    cap_in.release()
    cap_out.release()

def stabilize_video(input_path, output_path, window=30):
    """
    Основная функция стабилизации.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Не удалось открыть видео:", input_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # Читаем первый кадр
    ret, prev_frame = cap.read()
    if not ret:
        print("Видео пустое")
        return
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    # Список смещений между соседними кадрами
    dx_list = []
    dy_list = []

    print("Оценка движения между кадрами...")
    frame_count = 1
    while True:
        ret, curr_frame = cap.read()
        if not ret:
            break
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        dx, dy = compute_translation_from_flow(prev_gray, curr_gray)
        dx_list.append(dx)
        dy_list.append(dy)
        prev_gray = curr_gray
        frame_count += 1
        if frame_count % 50 == 0:
            print(f"Обработано {frame_count} кадров")

    cap.release()
    print(f"Всего кадров: {frame_count}")

    # Строим накопленную траекторию (относительно первого кадра)
    cum_x = np.cumsum([0] + dx_list)
    cum_y = np.cumsum([0] + dy_list)
    trajectory = np.column_stack((cum_x, cum_y))  # (N+1, 2)

    # Сглаживаем траекторию
    print("Сглаживание траектории...")
    smoothed_traj = smooth_trajectory(trajectory, window)

    # Вычисляем поправки для каждого кадра
    # Для кадра i (i от 0 до N) поправка = smoothed_traj[i] - trajectory[i]
    diff = smoothed_traj - trajectory  # (N+1, 2)

    # Применяем стабилизацию
    print("Применение стабилизации к кадрам...")
    cap = cv2.VideoCapture(input_path)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx == 0:
            # Первый кадр не меняем (можно и изменить, но для сохранения границ оставим)
            stabilized = frame
        else:
            dx_corr = diff[frame_idx, 0]
            dy_corr = diff[frame_idx, 1]
            # Матрица аффинного преобразования: только сдвиг
            # Знак: если траектория ушла вперёд, нужно сдвинуть назад
            M = np.float32([[1, 0, -dx_corr], [0, 1, -dy_corr]])
            stabilized = cv2.warpAffine(frame, M, (w, h))

        out.write(stabilized)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Стабилизированное видео сохранено: {output_path}")

    # Визуализация траекторий
    plot_trajectories(trajectory, smoothed_traj, frame_count)

    # Сохраняем примеры кадров для анализа
    save_comparison_frames(input_path, output_path)

def plot_trajectories(orig, smoothed, n_frames):
    """
    Строит график исходной и сглаженной траекторий по X и Y.
    """
    frames = range(len(orig))
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(frames, orig[:, 0], label='original X', alpha=0.7)
    plt.plot(frames, smoothed[:, 0], label='smoothed X', linewidth=2)
    plt.xlabel('Frame')
    plt.ylabel('Cumulative X (pixels)')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(frames, orig[:, 1], label='original Y', alpha=0.7)
    plt.plot(frames, smoothed[:, 1], label='smoothed Y', linewidth=2)
    plt.xlabel('Frame')
    plt.ylabel('Cumulative Y (pixels)')
    plt.legend()
    plt.grid(True)

    plt.suptitle('Траектория камеры (накопленная трансляция)')
    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/trajectory.png', dpi=150)
    plt.close()
    print("График траектории сохранён в figures/trajectory.png")

if __name__ == "__main__":
    input_video = "data/input_video.mp4"
    output_video = "data/stabilized_video.mp4"
    if not os.path.exists(input_video):
        print(f"Входное видео {input_video} не найдено")
    else:
        stabilize_video(input_video, output_video, window=30)
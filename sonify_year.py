#!/usr/bin/env python3
"""
Earth Voice · Year Sonification  v3
将2025年全年气候数据合成一首WAV音频文件

v3 核心改进：
- 全局归一化（保留天与天之间的动态差异）
- 温度→连续滤波器截止频率（不再是5档离散跳变）
- 扩展天气代码映射（51-67=雨, 71-77=雪, 80-82=阵雨, 85-86=雪暴）
- 风/雨用成形滤波噪声替代随机脉冲（消除咔嗒声）
- 天与天之间50ms交叉淡入淡出
- 更丰富的和声：加入泛音、微调失谐、动态和弦转位
- 湿度→更激进的混响空间感
- 增加幅度动态：风暴天更响，晴朗天更静
"""

import json, math, os, sys
import numpy as np
import soundfile as sf
from scipy import signal as sg
import warnings
warnings.filterwarnings('ignore')

SR = 44100
SEC_PER_DAY = 3.0
N_DAYS = 365
SAMPLES_PER_DAY = int(SEC_PER_DAY * SR)
XFADE_SAMPLES = int(0.05 * SR)  # 50ms 交叉淡入淡出

CO2_START = 422.0
CO2_END   = 425.0

# ── util ────────────────────────────────────────────────────
def clamp(v, lo, hi): return min(hi, max(lo, v))
def lerp(a, b, t): return a + (b - a) * clamp(t, 0, 1)
def midi2freq(m): return 440.0 * (2.0 ** ((m - 69) / 12.0))
def sine(f, n): return np.sin(2 * np.pi * f * np.arange(n) / SR).astype(np.float32)

# ── 带包络的正弦（音色更丰富）────────────────────────────
def tone(freq, n, amp=0.05, detune=0.0, overtones=3):
    """生成一个带泛音的音色"""
    out = np.zeros(n, np.float32)
    for h in range(1, overtones + 1):
        f = freq * h * (1 + detune * (0.001 if h > 1 else 0))
        a = amp / (h * h)  # 泛音递减
        out += sine(f, n) * a
    return out

# ── 混响：Schroeder 梳状 + 全通 ──────────────────────────
def reverb(audio, wet=0.3, decay=2.0):
    n = len(audio)
    out = audio.copy()
    # 6条梳状延迟线（比v2多2条，更丰富）
    comb_dlys = [int(d * SR) for d in [0.023, 0.029, 0.037, 0.043, 0.051, 0.059]]
    comb_gains = [0.72, 0.68, 0.64, 0.60, 0.56, 0.52]
    for dl, g in zip(comb_dlys, comb_gains):
        buf = np.zeros(n + dl, np.float32)
        for i in range(n):
            buf[i + dl] += buf[i] * g * (decay / 4.0) + audio[i]
        out += wet * buf[dl:dl + n]
    # 2条全通线（扩散）
    for ap_delay in [int(0.005 * SR), int(0.0017 * SR)]:
        buf = np.zeros(n + ap_delay, np.float32)
        g_ap = 0.5
        for i in range(n):
            out[i] += g_ap * buf[ap_delay]
            buf[ap_delay] = buf[0] + g_ap * audio[i]
    peak = np.max(np.abs(out)) + 1e-10
    if peak > 2.0:
        out = out / peak * 2.0
    return out.astype(np.float32)

# ── 低通滤波 ──────────────────────────────────────────────
def lpf(sig, cutoff_hz, order=2):
    n = len(sig)
    if n < 24 or cutoff_hz >= SR * 0.49:
        return sig
    nyq = SR * 0.5
    b, a = sg.butter(order, min(cutoff_hz, nyq * 0.99) / nyq, 'low')
    return sg.filtfilt(b, a, sig).astype(np.float32)

# ── 高通滤波 ──────────────────────────────────────────────
def hpf(sig, cutoff_hz, order=2):
    n = len(sig)
    if n < 24 or cutoff_hz < 20:
        return sig
    nyq = SR * 0.5
    b, a = sg.butter(order, min(cutoff_hz, nyq * 0.49) / nyq, 'high')
    return sg.filtfilt(b, a, sig).astype(np.float32)

# ── 带通滤波 ──────────────────────────────────────────────
def bpf(sig, low_hz, high_hz, order=2):
    n = len(sig)
    if n < 24:
        return sig
    nyq = SR * 0.5
    low = max(low_hz, 20) / nyq
    high = min(high_hz, nyq * 0.99) / nyq
    if low >= high:
        return sig
    b, a = sg.butter(order, [low, high], 'band')
    return sg.filtfilt(b, a, sig).astype(np.float32)

# ── 棕色噪声（低频为主）──────────────────────────────
def brown_noise(n, amp=0.25):
    x = np.random.normal(0, 1, n)
    y = np.cumsum(x)
    y = (y - np.mean(y)) / (np.std(y) + 1e-10)
    return (y * amp).astype(np.float32)

# ── 粉红噪声 ────────────────────────────────────────────
def pink_noise(n, amp=0.15):
    """Voss-McCartney 近似粉红噪声"""
    rows = 16
    out = np.zeros(n, np.float32)
    for r in range(rows):
        rng = np.random.default_rng(seed=r + int(np.random.randint(0, 99999)))
        step = 1 << r
        vals = rng.normal(0, 1, n // step + 2)
        for i in range(n):
            out[i] += vals[i // step]
    out /= (np.std(out) + 1e-10)
    return (out * amp).astype(np.float32)

# ── 成形噪声脉冲（风/雨用）────────────────────────────
def shaped_burst(dur_sec, amp, filter_type='lpf', cutoff=1000):
    """生成一个有包络的噪声脉冲，不会产生咔嗒声"""
    n = int(dur_sec * SR)
    if n < 10:
        return np.zeros(1, np.float32)
    noise = np.random.normal(0, 1, n).astype(np.float32)
    # 包络：快速起音 + 指数衰减
    att = min(int(0.003 * SR), n // 4)
    env = np.exp(-np.linspace(0, 5, n)).astype(np.float32)
    if att > 1:
        env[:att] = np.linspace(0, env[att], att).astype(np.float32)
    noise *= env * amp
    if filter_type == 'lpf':
        noise = lpf(noise, cutoff)
    elif filter_type == 'bpf':
        noise = bpf(noise, cutoff * 0.5, cutoff * 2)
    elif filter_type == 'hpf':
        noise = hpf(noise, cutoff)
    return noise

# ── 加载数据 ─────────────────────────────────────────────
def load_data(path):
    with open(path, encoding='utf-8') as f:
        js = json.load(f)
    daily = js['daily']
    n = len(daily['time'])
    out = []
    for i in range(n):
        def g(k):
            v = daily[k][i] if i < len(daily[k]) else None
            if v is not None and isinstance(v, (float, int)) and math.isnan(v): return None
            return v
        out.append({
            'date':   g('time'),
            'temp':   g('temperature_2m_mean'),
            'tempMin':g('temperature_2m_min'),
            'tempMax':g('temperature_2m_max'),
            'precip': g('precipitation_sum'),
            'rain':   g('rain_sum'),
            'code':   g('weather_code'),
            'wind':   g('wind_speed_10m_max'),
            'gust':   g('wind_gusts_10m_max'),
            'pres':   g('pressure_msl_mean'),
            'humid':  g('relative_humidity_2m_mean'),
            'cloud':  g('cloud_cover_mean'),
        })
    print(f'  已加载 {n} 天')
    return out

# ── 映射：一天 → 参数 ───────────────────────────────────
def map_day(w, day_idx, all_weather):
    # CO2：年度缓慢上升
    co2_t  = day_idx / N_DAYS
    co2_v  = lerp(CO2_START, CO2_END, co2_t)
    co2_n  = clamp((co2_v - 350) / 150, 0, 1)

    # 气压 → 和声稳定度
    p   = w['pres'] if w['pres'] is not None else 1013
    p_n = clamp((p - 960) / 80, 0, 1)
    # 和弦：高压=明亮大三和弦，低压=不和谐
    if   p > 1025:  chords = [48,52,55,60,64]   # C大7
    elif p > 1015:  chords = [48,52,55,60]       # Cmaj
    elif p > 1008:  chords = [48,52,55]          # C纯5
    elif p > 1000:  chords = [48,51,55]          # Cm
    elif p > 990:   chords = [48,49,55,58]       # Cm7b9
    else:           chords = [47,48,49,53,55,58] # 超不和谐簇
    p_stab = p_n

    # 温度 → 连续滤波器截止频率
    t    = w['temp'] if w['temp'] is not None else 15
    t_n  = clamp((t + 30) / 70, 0, 1)  # -30°C→0, 40°C→1
    # 连续映射：用指数曲线让变化更可感知
    tf = 400 * (2 ** (t_n * 5.5))  # ~400Hz(极冷) ~~14000Hz(极热)
    tf = clamp(tf, 300, 16000)

    # 风速 → 节奏密度
    wsp = w['wind'] if w['wind'] is not None else 3
    w_n = clamp(wsp / 15, 0, 1)  # 15m/s归一化（不是40）
    w_den = lerp(0.02, 0.8, w_n)

    # 湿度 → 混响空间
    h   = w['humid'] if w['humid'] is not None else 50
    h_n = h / 100
    h_rev = lerp(0.05, 0.75, h_n)
    h_dec = lerp(0.8, 5.0, h_n)

    # 降水
    r   = max(w['rain'] if w['rain'] is not None else 0,
              w['precip'] if w['precip'] is not None else 0)
    r_n = clamp(r / 30, 0, 1)
    r_type = 'none' if r<0.1 else 'drizzle' if r<1 else 'light' if r<3 else 'moderate' if r<8 else 'heavy' if r<20 else 'extreme'

    # 云量 → 高频搁架
    c   = w['cloud'] if w['cloud'] is not None else 30
    c_n = c / 100
    c_shelf = 2 if c<20 else 0 if c<50 else -6 if c<80 else -12

    # 天气代码 → 更细粒度的映射
    wc  = w['code'] if w['code'] is not None else 0
    # 雨（WMO 51-67, 80-82）
    is_rain = (51 <= wc <= 67) or (80 <= wc <= 82)
    # 雪（WMO 71-77, 85-86）
    is_snow = (71 <= wc <= 77) or (85 <= wc <= 86)
    # 雾（WMO 45-48）
    is_fog = (45 <= wc <= 48)
    # 雷暴（WMO 95-99）
    is_thunder = (95 <= wc <= 99)
    # 阵雨强度
    rain_intensity = 0
    if 51 <= wc <= 55: rain_intensity = 0.2  # 毛毛雨
    elif 56 <= wc <= 57: rain_intensity = 0.3  # 冻毛毛雨
    elif 61 <= wc <= 65: rain_intensity = 0.4 + (wc - 61) * 0.1  # 小到大雨
    elif 66 <= wc <= 67: rain_intensity = 0.5  # 冻雨
    elif 80 <= wc <= 82: rain_intensity = 0.3 + (wc - 80) * 0.2  # 阵雨
    elif is_rain: rain_intensity = 0.3
    # 如果实际降水高，增强
    if r > 5: rain_intensity = max(rain_intensity, clamp(r / 20, 0.2, 0.9))

    # 风暴/旋律：气压低+有雨 → 生成旋律
    storm_a = is_rain or is_thunder or (p < 1005 and r > 2)
    storm_i = clamp(rain_intensity + (0.3 if p < 1000 else 0), 0, 1)

    # 雷暴
    thund_p = 0.8 if is_thunder else (0.15 if (is_rain and p < 1000) else 0)

    # 雪 → 特殊音色（高频+轻微铃声感）
    snow_i = 0
    if is_snow:
        snow_i = clamp((wc - 70) / 10, 0.2, 0.7) if 71 <= wc <= 77 else 0.4

    # 雾 → 特殊处理（超混响+低通）
    fog_i = 0.5 if is_fog else 0

    # 整体幅度动态：风暴更响，晴朗更静
    base_amp = lerp(0.3, 1.0, clamp(
        rain_intensity * 0.4 + w_n * 0.2 + (1 - p_stab) * 0.3 + storm_i * 0.1,
        0, 1
    ))

    return {
        'co2':    {'v':co2_v,'n':co2_n,'f':28+co2_n*17},
        'pres':   {'p':p,'n':p_n,'chords':chords,'stab':p_stab},
        'temp':   {'t':t,'n':t_n,'tf':tf},
        'wind':   {'w':wsp,'n':w_n,'den':w_den},
        'humid':  {'h':h,'n':h_n,'rev':h_rev,'dec':h_dec},
        'rain':   {'r':r,'n':r_n,'type':r_type,'intensity':rain_intensity},
        'cloud':  {'c':c,'n':c_n,'shelf':c_shelf},
        'storm':  {'a':storm_a,'i':storm_i},
        'thund':  {'p':thund_p},
        'snow':   {'i':snow_i},
        'fog':    {'i':fog_i},
        'amp':    base_amp,
    }

# ── 合成一天 ───────────────────────────────────────────────
def synth_day(mp, n_samples, day_idx):
    n = n_samples
    mix = np.zeros(n, np.float32)

    # ═══ 1. CO2 持续音 ═══
    # 两个失谐正弦 + 粉红噪声底层，音量随CO2浓度上升
    f1 = mp['co2']['f']
    co2_amp = 0.06 * (0.5 + mp['co2']['n'] * 0.5)
    drone = tone(f1, n, amp=co2_amp, detune=0.003, overtones=2)
    drone += tone(f1 * 1.498, n, amp=co2_amp * 0.6, detune=-0.002, overtones=1)
    drone += pink_noise(n, amp=0.01 * mp['co2']['n'])
    # CO2 drone缓慢起伏（模拟呼吸感）
    breath = 0.7 + 0.3 * np.sin(2 * np.pi * 0.1 * np.arange(n) / SR).astype(np.float32)
    drone *= breath
    mix += drone

    # ═══ 2. 气压和声 ═══
    # 更丰富的和弦：加入八度、五度泛音，以及微失谐
    chord_amp = 0.035 * mp['pres']['stab']  # 高压更稳更响
    for i_m, midx in enumerate(mp['pres']['chords']):
        freq = midi2freq(midx)
        det = 0.002 * (1 if i_m % 2 == 0 else -1)
        # 包络：当天0.5s渐入，最后1s渐出
        env = np.ones(n, np.float32)
        att = min(int(0.5 * SR), n)
        rel_start = max(n - int(1.0 * SR), 0)
        if att > 1: env[:att] = np.linspace(0, 1, att)
        if rel_start < n - 1: env[rel_start:] = np.linspace(1, 0, n - rel_start)
        # 主音 + 轻微失谐副本（增加丰富度）
        chord_tone = tone(freq, n, amp=chord_amp, detune=det, overtones=3)
        chord_tone += tone(freq * 1.002, n, amp=chord_amp * 0.3, detune=-det, overtones=2)
        chord_tone *= env
        mix += chord_tone

    # ═══ 3. 温度 → 频谱重心（低通滤波）═══
    # 用连续截止频率，创建平滑的音色变化
    # 极冷：低频沉闷；温暖：明亮开放；酷热：全频段+高频嘶嘶
    if mp['temp']['tf'] < SR * 0.49:
        mix = lpf(mix, mp['temp']['tf'])

    # 酷热额外层：高频嘶嘶声（>30°C）
    if mp['temp']['t'] is not None and mp['temp']['t'] > 28:
        heat_n = clamp((mp['temp']['t'] - 28) / 12, 0, 1)
        heat = pink_noise(n, amp=0.015 * heat_n)
        heat = hpf(heat, 6000)
        # 高温嘶嘶缓慢脉动
        pulse = 0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * np.arange(n) / SR).astype(np.float32)
        mix += heat * pulse

    # ═══ 4. 风 → 节奏纹理 ═══
    # 不再是随机咔嗒脉冲，而是成形的滤波噪声带
    if mp['wind']['den'] > 0.03:
        # 生成持续的风纹理，用幅度包络创造"阵风"
        wind_n = int(SEC_PER_DAY * mp['wind']['den'] * 2 * SR)  # 总风噪声采样数
        wind_n = min(wind_n, n)
        if wind_n > 100:
            # 风的纹理：带通滤波噪声
            wind_base = np.random.normal(0, 1, n).astype(np.float32)
            wind_cutoff = 300 + mp['wind']['n'] * 2000  # 风越大越明亮
            wind_base = bpf(wind_base, wind_cutoff * 0.5, wind_cutoff * 2)
            # 阵风包络：多个不同频率的正弦叠加
            gust_env = np.zeros(n, np.float32)
            for gf in [0.3, 0.7, 1.3, 2.1, 3.7]:
                gust_env += np.sin(2 * np.pi * gf * np.arange(n) / SR + np.random.uniform(0, 6.28))
            gust_env = (gust_env / (np.max(np.abs(gust_env)) + 1e-10) * 0.5 + 0.5).astype(np.float32)
            # 只保留密度比例的活跃部分
            threshold = 1.0 - mp['wind']['den']
            gust_mask = (gust_env > threshold).astype(np.float32)
            # 平滑mask避免咔嗒
            from scipy.ndimage import uniform_filter1d
            gust_mask = uniform_filter1d(gust_mask, size=int(0.05 * SR)).astype(np.float32)
            wind_base *= gust_mask * 0.04 * mp['wind']['n']
            mix += wind_base

    # ═══ 5. 湿度 → 混响空间 ═══
    if mp['humid']['rev'] > 0.05:
        mix = reverb(mix, wet=mp['humid']['rev'], decay=mp['humid']['dec'])

    # ═══ 6. 降水 → 打击乐 ═══
    if mp['rain']['intensity'] > 0.05:
        # 根据雨类型选择不同的打击纹理
        ri = mp['rain']['intensity']
        # 打击密度
        if mp['rain']['type'] == 'drizzle':
            hits_per_sec = 2
            hit_dur = 0.02
            hit_cutoff = 4000
            hit_amp = 0.03
        elif mp['rain']['type'] == 'light':
            hits_per_sec = 4
            hit_dur = 0.025
            hit_cutoff = 3000
            hit_amp = 0.05
        elif mp['rain']['type'] == 'moderate':
            hits_per_sec = 8
            hit_dur = 0.03
            hit_cutoff = 2500
            hit_amp = 0.07
        elif mp['rain']['type'] == 'heavy':
            hits_per_sec = 14
            hit_dur = 0.04
            hit_cutoff = 2000
            hit_amp = 0.10
        else:  # extreme
            hits_per_sec = 20
            hit_dur = 0.05
            hit_cutoff = 1800
            hit_amp = 0.13

        n_hits = int(hits_per_sec * SEC_PER_DAY * ri)
        n_hits = min(n_hits, 200)  # 上限
        if n_hits > 0:
            positions = np.sort(np.random.choice(
                max(1, n - int(hit_dur * SR)), n_hits, replace=False
            ))
            for pos in positions:
                burst = shaped_burst(hit_dur, hit_amp * ri, 'bpf', hit_cutoff)
                e = min(pos + len(burst), n)
                actual_len = e - pos
                if actual_len > 0:
                    mix[pos:e] += burst[:actual_len]

    # ═══ 7. 云 → 高频搁架均衡 ═══
    shelf_db = mp['cloud']['shelf']
    if abs(shelf_db) > 0.5:
        hi = mix - lpf(mix, 4000)
        mix = mix + hi * (shelf_db / 10.0)

    # ═══ 8. 雪 → 高频铃声/晶体感 ═══
    if mp['snow']['i'] > 0.05:
        si = mp['snow']['i']
        # 高频铃声：小音量的高频正弦脉冲
        n_bells = int(3 * SEC_PER_DAY * si)
        n_bells = min(n_bells, 50)
        if n_bells > 0:
            positions = np.sort(np.random.choice(max(1, n - int(0.3*SR)), n_bells, replace=False))
            for pos in positions:
                # 随机选择一个高频泛音
                bell_freq = midi2freq(np.random.choice([72, 74, 76, 79, 81, 84, 86, 88]))
                dur = 0.15 + np.random.uniform(0, 0.15)
                e = min(pos + int(dur * SR), n)
                t_slice = np.arange(e - pos) / SR
                bell = np.sin(2 * np.pi * bell_freq * t_slice).astype(np.float32)
                bell_env = np.exp(-t_slice * 8).astype(np.float32)
                bell *= bell_env * 0.03 * si
                mix[pos:e] += bell

    # ═══ 9. 雾 → 极度混响+低通 ═══
    if mp['fog']['i'] > 0.1:
        fog_mask = pink_noise(n, amp=0.02 * mp['fog']['i'])
        fog_mask = lpf(fog_mask, 800)
        fog_mask = reverb(fog_mask, wet=0.6, decay=4.0)
        mix += fog_mask

    # ═══ 10. 风暴旋律 ═══
    # 气压低+有降水时触发——旋律"生命体"
    if mp['storm']['a'] and mp['storm']['i'] > 0.1:
        si = mp['storm']['i']
        # 旋律音阶：根据不稳定程度选择
        if si < 0.3:
            # 轻微不安：小调五声
            notes = [55, 57, 58, 60, 62, 64, 65, 67]
        elif si < 0.6:
            # 中等风暴：全音阶
            notes = [55, 57, 59, 61, 63, 65, 67, 69]
        else:
            # 强风暴：半音阶
            notes = list(range(53, 70))
        # 旋律密度：每秒几个音
        notes_per_sec = lerp(0.5, 4, si)
        n_notes = int(notes_per_sec * SEC_PER_DAY)
        n_notes = min(n_notes, 80)
        if n_notes > 0:
            positions = np.sort(np.random.choice(max(1, n - int(0.5*SR)), n_notes, replace=False))
            for pos in positions:
                freq = midi2freq(notes[np.random.randint(0, len(notes))])
                dur = lerp(0.3, 0.1, si)
                e = min(pos + int(dur * SR), n)
                t_slice = np.arange(e - pos) / SR
                note = np.sin(2 * np.pi * freq * t_slice).astype(np.float32)
                # 三角波泛音
                note += np.sin(2 * np.pi * freq * 3 * t_slice).astype(np.float32) * 0.15
                env = np.exp(-t_slice * lerp(4, 10, si)).astype(np.float32)
                note *= env * 0.04 * si
                mix[pos:e] += note

    # ═══ 11. 雷声 ═══
    if mp['thund']['p'] > 0.05:
        tp = mp['thund']['p']
        n_t = max(1, int(0.3 * SEC_PER_DAY * tp))
        n_t = min(n_t, 10)
        positions = np.sort(np.random.choice(max(1, n - int(2*SR)), n_t, replace=False))
        for pos in positions:
            dur = lerp(0.5, 1.5, tp)
            e = min(pos + int(dur * SR), n)
            t_slice = np.arange(e - pos) / SR
            # 低频隆隆声
            thunder = brown_noise(e - pos, amp=0.15 * tp)
            thunder = lpf(thunder, 300 + tp * 200)
            # 指数衰减
            decay_env = np.exp(-t_slice * lerp(2, 0.5, tp)).astype(np.float32)
            thunder *= decay_env
            mix[pos:e] += thunder

    # ═══ 应用幅度动态 ═══
    mix *= mp['amp']

    # ═══ 不做每日归一化！保留天与天的响度差异 ═══
    # 只做软削波防止溢出
    mix = np.tanh(mix * 1.5).astype(np.float32) / 1.5

    return mix

# ── 交叉淡入淡出拼接 ─────────────────────────────────
def crossfade_concat(chunks, xfade_n):
    """将多个音频块用交叉淡入淡出拼接，消除拼接咔嗒"""
    total_len = len(chunks) * len(chunks[0])
    result = np.zeros(N_DAYS * SAMPLES_PER_DAY, np.float32)
    offset = 0
    for i, chunk in enumerate(chunks):
        n = len(chunk)
        end = offset + n
        if end > len(result):
            end = len(result)
            n = end - offset
        if i == 0:
            # 第一天直接写入
            result[offset:end] = chunk[:n]
        else:
            # 交叉淡入淡出区域
            xf = min(xfade_n, n // 2, offset)
            if xf > 1:
                # 淡出前一天尾部
                fade_out = np.linspace(1, 0, xf).astype(np.float32)
                fade_in = np.linspace(0, 1, xf).astype(np.float32)
                result[offset:offset+xf] = result[offset:offset+xf] * fade_out + chunk[:xf] * fade_in
                # 剩余部分直接写入
                result[offset+xf:end] = chunk[xf:n]
            else:
                result[offset:end] = chunk[:n]
        offset += n
    return result

# ── 主程序 ─────────────────────────────────────────────────
def main():
    base = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base, 'tokyo_2025_weather.json'),
        os.path.join(base, '..', 'tokyo_2025_weather.json'),
    ]
    json_path = None
    for c in candidates:
        if os.path.exists(c):
            json_path = c
            break
    if json_path is None:
        print('错误：未找到 tokyo_2025_weather.json')
        sys.exit(1)
    print(f'  数据文件: {os.path.basename(json_path)}')

    print('地球之声 · 2025年度声化 v3')
    print('=' * 50)

    # 1. 加载数据
    print('\n[1/4] 加载气候数据...')
    weather = load_data(json_path)

    # 2. 计算映射
    print('\n[2/4] 计算声学映射...')
    mappings = [map_day(w, i, weather) for i, w in enumerate(weather)]
    print(f'  {len(mappings)} 天映射完成')

    # 打印一些关键参数范围来验证
    temps = [m['temp']['tf'] for m in mappings]
    amps = [m['amp'] for m in mappings]
    storms = sum(1 for m in mappings if m['storm']['a'])
    rains = sum(1 for m in mappings if m['rain']['intensity'] > 0.05)
    snows = sum(1 for m in mappings if m['snow']['i'] > 0.05)
    fogs = sum(1 for m in mappings if m['fog']['i'] > 0.1)
    print(f'  温度滤波范围: {min(temps):.0f}~{max(temps):.0f} Hz')
    print(f'  幅度动态: {min(amps):.2f}~{max(amps):.2f}')
    print(f'  风暴天: {storms}, 雨天: {rains}, 雪天: {snows}, 雾天: {fogs}')

    # 3. 合成音频
    print('\n[3/4] 合成音频...')
    chunks = []
    for day in range(N_DAYS):
        if day % 30 == 0:
            print(f'  {day:3d}/{N_DAYS} 天 ({day/N_DAYS*100:.0f}%)')
        chunk = synth_day(mappings[day], SAMPLES_PER_DAY, day)
        chunks.append(chunk)
    print(f'  合成完成，拼接中...')

    # 4. 交叉淡入淡出拼接
    full = crossfade_concat(chunks, XFADE_SAMPLES)

    # 5. 全局归一化（只做一次，保留所有天的动态差异）
    print('\n[4/4] 全局归一化...')
    peak = np.max(np.abs(full))
    if peak > 0:
        full = (full / peak * 0.92).astype(np.float32)

    # 保存高保真版
    out_hq = os.path.join(base, 'earth_voice_tokyo_2025_v3.wav')
    sf.write(out_hq, full, SR)
    sz_hq = os.path.getsize(out_hq) / 1024**2

    # 保存轻量版（22050Hz 16bit）
    out_lw = os.path.join(base, 'earth_voice_tokyo_2025_v3_22k.wav')
    # 降采样
    if SR != 22050:
        from scipy.signal import resample
        n_new = int(len(full) * 22050 / SR)
        full_22 = sg.resample(full, n_new).astype(np.float32)
    else:
        full_22 = full
    sf.write(out_lw, full_22, 22050, subtype='PCM_16')
    sz_lw = os.path.getsize(out_lw) / 1024**2

    print(f'\n  高保真版: {os.path.basename(out_hq)} ({sz_hq:.1f} MB)')
    print(f'  轻量版:   {os.path.basename(out_lw)} ({sz_lw:.1f} MB)')
    print(f'  时长: {len(full)/SR/60:.1f} 分钟')
    print('\n完成！')

if __name__ == '__main__':
    main()

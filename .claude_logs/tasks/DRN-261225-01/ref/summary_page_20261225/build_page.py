# 12-24 ~ 25 실험 정리 페이지를 만든다. 수치는 원본에서 다시 계산한 값(주석에 출처)과 json 에서 읽은 값만 쓴다.
import json, os
A = '/home/jemo/.claude/jobs/f00bac8d/tmp/art/'
T = '/home/jemo/.claude/jobs/f00bac8d/tmp/'
css = open('/home/jemo/cl-jemo/labdesign/build/css/astra.css', encoding='utf-8').read()
pred = json.load(open(A + 'pred_meta.json', encoding='utf-8'))
feat = json.load(open(A + 'feat_meta.json', encoding='utf-8'))
cal = json.load(open(T + 'calib/wsel_rec.json', encoding='utf-8'))
rf = json.load(open(T + 'rfcheck/rf100.json', encoding='utf-8'))['probe']
# 센서 입력 정보 복원 측정(monitoring 세션, NAS analysis_logs/sensor_info_loss_20261225 의 사본)
four = json.load(open(A + 'info/four.json', encoding='utf-8')); lonly = json.load(open(A + 'info/lidar_only.json', encoding='utf-8'))
BL = [0, 1, 3, 6, 12, 18, 24]; SENS = (('lidar', 'LiDAR'), ('event', 'event'), ('radar', 'radar')); PK = ('b24', 'b24+raw', 'b24+raw@shuffled')
# 따로 학습한 전용 인코더(첫 시드)의 결합 측정: 이 세션의 CPU 계산(tmp/sa_stack)
sa_meta = json.load(open(A + 'sa_meta.json', encoding='utf-8'))
# 서버 측정 원본(허브로 옮긴 사본): 단독 인코더 모든 팔 · 두 시드
SO = '/mnt/SSD2/sparse_standalone_20261225/out/'
s4 = json.load(open(SO + 'stack_4sensor.json')); sL = json.load(open(SO + 'stack_lidar.json'))
dg = json.load(open(SO + 'diag.json')); dgB = json.load(open(SO + 'diag_Bstab.json'))
PR = dict(dg['probe']); PR.update(dgB['probe']); FS = dict(dg['feat_stats_const_effrank_dead']); FS.update(dgB['feat_stats_const_effrank_dead'])
# 참고값(LiDAR 단독 DINOv3, 4센서 다른 시드)과 상한은 이 세션의 CPU 계산
s4ref = json.load(open(T + 'sa_stack/stack4_AC_s902.json')); f4 = json.load(open(T + 'sa_stack/fixedw4.json')); f4s = json.load(open(T + 'sa_stack/fixedw4_server.json'))
def rd(s, reader, name):
    v = s['readers'][reader]; dr = v['delta_raw'][name]; dn = v['delta_raw'][name + '@null']; bt = v['variants'][name]['boot']
    return {'d': dr['all'], 'day': dr['day'], 'night': dr['night'], 'null': dn['all'], 'nullnight': dn['night'], 'lo': bt[1], 'hi': bt[2]}
ARMS = [('A_s20260902', '지금 인코더, 시드 1'), ('A_s20260821', '지금 인코더, 시드 2'), ('C_s20260902', '사전학습 ConvNeXt, 시드 1'), ('C_s20260821', '사전학습 ConvNeXt, 시드 2')]
REFS = [('lidar_dinov3', '참고: 동결 DINOv3 로 읽는 LiDAR 단독 모델'), ('fused_other_seed', '참고: 4센서 모델의 다른 시드')]
sa = {'stack4': [{'label': lab, 'alone': s4['raw_argmax_miou'][n], 'wsel': rd(s4, 'wsel', n), 'mix': rd(s4, 'mix', n), 'oracle': f4s['extras'][n]['oracle']['all'], 'hl': n.startswith('C_')} for n, lab in ARMS]
                + [{'label': lab, 'alone': f4['extras'][n]['alone']['all'], 'wsel': rd(s4ref, 'wsel', n), 'mix': rd(s4ref, 'mix', n), 'oracle': f4['extras'][n]['oracle']['all'], 'hl': False} for n, lab in REFS],
      'stackL': [{'label': lab, 'wsel': rd(sL, 'wsel', n), 'mix': rd(sL, 'mix', n), 'hl': n.startswith('C_')} for n, lab in ARMS],
      'diag': [{'label': lab, 'eff': round(FS[n][1], 2), 'probe': PR['sa:' + n][0], 'rand': PR['sa_rand:' + n][0],
                'lin': round(PR['b24+sa:' + n + '@lin'][0] - PR['b24@lin'][0], 2), 'linrand': round(PR['b24+sa_rand:' + n + '@lin'][0] - PR['b24@lin'][0], 2),
                'mlp': round(PR['b24+sa:' + n][0] - PR['b24'][0], 2), 'mlprand': round(PR['b24+sa_rand:' + n][0] - PR['b24'][0], 2), 'hl': n.startswith('C_')} for n, lab in ARMS],
      'b24': PR['b24'][0], 'b24lin': PR['b24@lin'][0], 'b6': PR['b6'][0], 'raw4': round(s4['raw']['all'], 2), 'rawL': round(sL['raw']['all'], 2)}
# 새 LiDAR 지도를 넣은 4센서 학습(DRN-261226-01) 두 시드: 평가 결과 파일의 허브 사본에서 읽는다(없는 칸은 '측정 중')
def _run(sn):
    r = {'all': None, 'rect': None, 'noL': None, 'L': None, 'rgb': None}
    if os.path.exists(sn + 'sr/report.json'):
        _r = json.load(open(sn + 'sr/report.json'))['results']; r.update(all=round(_r['1536/square']['mIoU_present'], 4), rect=round(_r['1536/rect']['mIoU_present'], 4))
    for _cell, _key in (('img+event+radar', 'noL'), ('lidar', 'L'), ('img', 'rgb')):
        _p = sn + f'emm_1536/{_cell}/report.json'
        if os.path.exists(_p): r[_key] = round(json.load(open(_p))['official_native_1080x1920']['mIoU_present_classes'], 2)
    return r
SN1 = '/mnt/SSD2/sparse_standalone_20261225/eval_226_01_snapshot/'; SN2 = '/mnt/SSD2/sparse_standalone_20261225/eval_226_01_s3_snapshot/'; SN3 = '/mnt/SSD2/sparse_standalone_20261225/eval_227_01_s4_snapshot/'
new4 = [{'grp': 'base', 'label': '기준 단일 패스, 시드 1', 'tr': 80.94, 'all': 82.0555, 'rect': 82.2535, 'noL': 81.18, 'L': 48.91, 'rgb': 81.17, 'hl': False},
        {'grp': 'base', 'label': '기준 단일 패스, 시드 2', 'tr': 80.54, 'all': 81.9857, 'rect': 81.9975, 'noL': 81.42, 'L': 47.33, 'rgb': 81.27, 'hl': False},
        {'grp': 'base', 'label': '기준 단일 패스, 시드 3', 'tr': 80.51, 'all': 81.9685, 'rect': 81.7936, 'noL': 81.10, 'L': 49.35, 'rgb': 81.17, 'hl': False},
        {'grp': 'cmp', 'label': 'LiDAR 에만 값 보존 축소, 시드 1 (한 변수 비교 대상)', 'tr': 80.89, 'all': 81.94, 'rect': 81.86, 'noL': 81.09, 'L': 51.28, 'rgb': 81.23, 'hl': False},
        dict(grp='new', label='위 + 새 LiDAR 지도, 시드 1', tr=81.28, hl=True, **_run(SN1)),
        dict(grp='new', label='위 + 새 LiDAR 지도, 시드 2', tr=80.95, hl=True, **_run(SN2)),
        dict(grp='new', label='위 + 새 LiDAR 지도, 시드 3', tr=80.91, hl=True, **_run(SN3)),
        {'grp': 'abl', 'label': '요소 분해: 움직임 보정만, 시드 1', 'short': '움직임 보정만', 'tr': 81.18, 'all': 82.1093, 'rect': 82.1826, 'noL': 81.34, 'L': 54.02, 'rgb': 80.98, 'hl': False},
        {'grp': 'abl', 'label': '요소 분해: 움직임 보정 + 점 7×7 최댓값, 시드 1', 'short': '움직임 보정 + 점 7×7 최댓값', 'tr': 80.98, 'all': 82.0376, 'rect': 82.2701, 'noL': 81.08, 'L': 55.18, 'rgb': 80.78, 'hl': False}]
info = {'blocks': BL,
        'occ': [{'name': n, 'v': [four['recon_R2'][f'{s}/b{b}']['occ'] for b in BL]} for s, n in SENS],
        'val': [{'name': n, 'v': [four['recon_R2'][f'{s}/b{b}']['val'] for b in BL]} for s, n in SENS],
        'probe': [{'label': n + ' (4센서 모델)', 'v': [four['class_probe'][f'{s}/{k}'][0] for k in PK]} for s, n in SENS]
                 + [{'label': 'LiDAR (LiDAR 단독 모델)', 'v': [lonly['class_probe'][f'lidar/{k}'][0] for k in PK]}],
        'enc': [{'label': '동결 ViT 블록 6 토큰', 'v': [lonly['recon_R2']['lidar/b6'][k] for k in ('occ', 'val')]},
                {'label': '전용 인코더, 함께 학습한 뒤', 'v': [lonly['recon_R2']['lidar/trained_enc'][k] for k in ('occ', 'val')]},
                {'label': '전용 인코더, 무작위 초기화', 'v': [lonly['recon_R2']['lidar/rand_enc'][k] for k in ('occ', 'val')]}],
        'rank': four['patch_embed']['rank>1e-3'], 'cond': round(four['patch_embed']['cond'])}

raw = cal['raw']['all']
def run(reader, name):
    r = cal['runs'][f'rec/{reader}/{name}']
    return {'d': round(r['all'] - raw, 2), 'day': round(r['day'] - cal['raw']['day'], 2), 'night': round(r['night'] - cal['raw']['night'], 2),
            'lo': r['boot_sd_p5_p95'][1], 'hi': r['boot_sd_p5_p95'][2], 'w': r.get('w_picked')}
calib = {rd: {nm: run(rd, nm) for nm in ('lidar_dinov3', 'lidar_dinov3@other_rec', 'fused_other_seed', 'fused_other_seed@other_rec')} for rd in ('wsel', 'mix', 'mixc')}

DATA = {
    # LiDAR 단독 학습 모델, 공식 val (1536, 1024). L0·L1·L2 = DRN-261222-02 보고 원본, 움직임 보정 = hinton chain.log 2026-12-25, 7x7 가까운 점 우선 = monitoring 보고 2026-12-26 00:45
    'lidarOnly': [
        {'label': '지금 입력 그대로', 'a': 53.52, 'b': 59.02},
        {'label': '값 보존 축소', 'a': 56.56, 'b': 60.49},
        {'label': '값 보존 축소 + 전용 인코더', 'a': 57.01, 'b': 61.03},
        {'label': '값 보존 축소 + 움직임 보정 지도', 'a': 58.55, 'b': 62.96},
        {'label': '위 + 점 7×7, 가까운 점 우선', 'a': 65.34, 'b': 66.20},
    ],
    # 4센서 모델, 공식 val 정사각 1536. 원본 report.json 에서 다시 계산(2026-12-25)
    'four': [
        {'label': '기준 단일 패스', 'all': 82.06, 'noL': 81.18, 'L': 48.91, 'rgb': 81.17, 'rect': 82.25},
        {'label': '세 센서에 값 보존 축소', 'all': 81.77, 'noL': 80.96, 'L': 51.18, 'rgb': 81.07, 'rect': 81.65},
        {'label': 'LiDAR 에만 값 보존 축소', 'all': 81.94, 'noL': 81.09, 'L': 51.28, 'rgb': 81.23, 'rect': 81.86},
        {'label': '센서별 전용 인코더', 'all': 82.17, 'noL': 81.41, 'L': 51.87, 'rgb': 81.21, 'rect': 82.31},
    ],
    # 예전 4센서 모델 셋(다른 레시피), 공식 val 1536. 원본 report.json 18개에서 계산(2026-12-24)
    'old': [
        {'label': '7×7 지도로 학습', 'all': 83.27, 'noL': 81.33, 'L': 56.19},
        {'label': '기준 시드 2', 'all': 82.63, 'noL': 79.95, 'L': 46.95},
        {'label': '기준 시드 3', 'all': 82.52, 'noL': 79.43, 'L': 43.09},
    ],
    # 토큰 구분력(2층 분류기, val 100장). NAS l2_inject_ablation_20261224, drone-demo muses_inj3_20261225
    'probe': [
        {'label': '원본 화소 16×16', 'v': 8.85, 'c': 3},
        {'label': '전용 인코더, 무작위 초기화', 'v': 9.35, 'c': 3},
        {'label': '전용 인코더, 함께 학습 (LiDAR 단독 모델)', 'v': 7.36, 'c': 2},
        {'label': '전용 인코더, 함께 학습 (4센서 모델)', 'v': 4.28, 'c': 2},
        {'label': '동결 ViT 블록 6 토큰', 'v': 21.14, 'c': 1},
        {'label': '동결 ViT 블록 24 토큰 (선형 분류기)', 'v': 51.04, 'c': 1},
    ],
    'context': [
        {'label': '그 칸(16화소)만', 'v': rf['ctx1'][0], 'c': 3},
        {'label': '주변 48화소까지', 'v': rf['ctx3'][0], 'c': 3},
        {'label': '주변 144화소까지', 'v': rf['ctx9'][0], 'c': 3},
        {'label': '주변 432화소까지', 'v': rf['ctx27'][0], 'c': 3},
        {'label': '432화소 + 위치', 'v': rf['ctx27+pos'][0], 'c': 3},
        {'label': '위치(세로 · 가로 좌표)만', 'v': rf['pos'][0], 'c': 2},
        {'label': '참고: 동결 ViT 블록 6 토큰', 'v': 21.14, 'c': 1},
    ],
    # 고정 비중으로 더했을 때(학습 없음), tools 밖 진단 스크립트 fixedw.py, 2026-12-25
    'weights': {
        'w': ['0.1', '0.25', '0.5', '1.0', '2.0'],
        'lidar': [-0.13, -0.55, -2.21, -4.90, -9.27],
        'seed': [0.13, 0.28, 0.42, 0.53, 0.41],
        'oracleLidar': 4.91, 'oracleSeed': 3.01,
    },
    'info': info, 'sa': sa, 'new4': new4,
    'who': pred['summary'], 'picked': pred['picked'], 'feat': feat, 'calib': calib, 'raw': round(raw, 2),
    # 2층 분류기 읽기의 흔들림. step 3000 = stack_4sensor_ref.json(직접 읽음), 6000 · 12000 = 측정 세션이 보고한 값
    'mlp': [
        {'steps': 3000, 'base': 80.80, 'null': -1.81, 'net': 1.17},
        {'steps': 6000, 'base': 80.68, 'null': -0.92, 'net': 0.14},
        {'steps': 12000, 'base': 79.80, 'null': -1.25, 'net': 0.13},
    ],
    # 평가 입력: 정사각 채움 대 채움 없음, 공식 val 1536. NAS muses_rect_eval_20261224
    'pad': [
        {'label': '단일 패스, 지금 학습 크기', 'a': 82.06, 'b': 82.25},
        {'label': '단일 패스, DGFusion 학습 크기', 'a': 79.77, 'b': 82.58},
        {'label': '위 + 공유 안내 어댑터', 'a': 79.96, 'b': 82.50},
        {'label': '위 + 값 교환 어댑터', 'a': 80.24, 'b': 82.81},
    ],
}

def fig(src, cap, alt):
    return f'<figure class="shot"><img src="img/{src}" alt="{alt}" loading="lazy" width="512" height="288"><figcaption>{cap}</figcaption></figure>'

TAGS = {'night_lidar': '밤 영상 가운데 "LiDAR 단독만 맞힌 화소" 비율이 가장 큰 영상', 'day_lidar': '낮 영상 가운데 같은 비율이 가장 큰 영상',
        'median': '4센서 모델의 화소 정확도가 중앙값인 영상', 'worst': '4센서 모델의 화소 정확도가 가장 낮은 영상', 'base_only': '"4센서만 맞힌 화소" 비율이 가장 큰 영상'}
CELL = {'clear': '맑음', 'fog': '안개', 'rain': '비', 'snow': '눈', 'day': '낮', 'night': '밤'}
def cellname(c):
    a, b = c.replace('/', '_').split('_'); return f'{CELL[a]} · {CELL[b]}'

pred_html = ''
for p in pred['picked']:
    t = p['tag']
    pred_html += f'''<article class="example">
<h4>{TAGS[t]} <span class="tag">{cellname(p['cell'])}</span></h4>
<div class="shots five">
{fig(f'pred_{t}_rgb.jpg', '카메라 영상', '카메라 영상')}
{fig(f'pred_{t}_gt.png', '정답', '정답 라벨 지도')}
{fig(f'pred_{t}_fused.png', '4센서 모델의 예측', '4센서 모델의 예측 지도')}
{fig(f'pred_{t}_lidar.png', 'LiDAR 단독 모델의 예측', 'LiDAR 단독 모델의 예측 지도')}
{fig(f'pred_{t}_who.png', '누가 맞혔나', '화소마다 어느 모델이 맞혔는지 나타낸 지도')}
</div>
<p class="note">이 영상의 화소 비율: 둘 다 맞음 {p['both']}% · 4센서만 맞음 {p['base_only']}% · LiDAR 단독만 맞음 {p['lidar_only']}% · 둘 다 틀림 {p['none']}%</p>
</article>'''

sa_html = ''
for t, m in sa_meta.items():
    fm = feat[t]; a, c = m['A'], m['C']
    sa_html += f'''<article class="example">
<h4>{TAGS[t]} <span class="tag">{cellname(fm['cell'])}</span></h4>
<div class="shots four">
{fig(f'feat_{t}_gt.png', '정답', '정답 라벨 지도')}
{fig(f'feat_{t}_pred.png', f"동결 DINOv3 로 읽은 예측 (화소 정확도 {fm['pred_px_acc']}%)", 'LiDAR 단독 DINOv3 모델의 예측 지도')}
{fig(f'sa_{t}_A_pred.png', f"지금 인코더, 따로 학습 ({a['pred_px_acc']}%)", '따로 학습한 지금 인코더의 예측 지도')}
{fig(f'sa_{t}_C_pred.png', f"사전학습 ConvNeXt, 따로 학습 ({c['pred_px_acc']}%)", '따로 학습한 사전학습 ConvNeXt 의 예측 지도')}
{fig(f'feat_{t}_lidar.png', 'LiDAR 입력 지도', 'LiDAR 입력 지도')}
{fig(f'feat_{t}_b24.png', '동결 ViT 블록 24 토큰', '블록 24 토큰의 주성분 그림')}
{fig(f'sa_{t}_A_feat.png', '지금 인코더의 특징<br><span>유효 차원 ' + str(a['eff_rank']) + ' / 256</span>', '따로 학습한 지금 인코더 특징의 주성분 그림')}
{fig(f'sa_{t}_C_feat.png', 'ConvNeXt 의 특징(머리가 읽는 층)<br><span>유효 차원 ' + str(c['eff_rank']) + ' / 128</span>', '따로 학습한 ConvNeXt 특징의 주성분 그림')}
</div>
</article>'''

feat_html = ''
for t, m in feat.items():
    st = lambda k: f"유효 차원 {m[k]['eff_rank']} / {m[k]['dim']}, 첫 방향이 {m[k]['ev'][0]}%"
    feat_html += f'''<article class="example">
<h4>{TAGS[t]} <span class="tag">{cellname(m['cell'])}</span></h4>
<div class="shots four">
{fig(f'feat_{t}_rgb.jpg', '카메라 영상 (참고용. 이 모델은 보지 않습니다)', '카메라 영상')}
{fig(f'feat_{t}_lidar.png', f"LiDAR 입력 지도 (값이 있는 화소 {m['lidar_valid_pct']}%)", 'LiDAR 입력 지도')}
{fig(f'feat_{t}_gt.png', '정답', '정답 라벨 지도')}
{fig(f'feat_{t}_pred.png', f"LiDAR 단독 모델의 예측 (화소 정확도 {m['pred_px_acc']}%)", 'LiDAR 단독 모델의 예측 지도')}
{fig(f'feat_{t}_encrand.png', '전용 인코더, 무작위 초기화<br><span>' + st('encrand') + '</span>', '무작위 초기화 인코더 출력의 주성분 그림')}
{fig(f'feat_{t}_encjoint.png', '전용 인코더, 함께 학습한 뒤<br><span>' + st('encjoint') + '</span>', '함께 학습한 인코더 출력의 주성분 그림')}
{fig(f'feat_{t}_b6.png', '동결 ViT 블록 6 토큰<br><span>' + st('b6') + '</span>', '블록 6 토큰의 주성분 그림')}
{fig(f'feat_{t}_b24.png', '동결 ViT 블록 24 토큰<br><span>' + st('b24') + '</span>', '블록 24 토큰의 주성분 그림')}
</div>
</article>'''

CLASSES = [('road', '128,64,128'), ('sidewalk', '244,35,232'), ('building', '70,70,70'), ('wall', '102,102,156'), ('fence', '190,153,153'), ('pole', '153,153,153'), ('traffic light', '250,170,30'), ('traffic sign', '220,220,0'), ('vegetation', '107,142,35'), ('terrain', '152,251,152'), ('sky', '70,130,180'), ('person', '220,20,60'), ('rider', '255,0,0'), ('car', '0,0,142'), ('truck', '0,0,70'), ('bus', '0,60,100'), ('train', '0,80,100'), ('motorcycle', '0,0,230'), ('bicycle', '119,11,32')]
legend = ''.join(f'<span class="chip"><i style="background:rgb({c})"></i>{n}</span>' for n, c in CLASSES)

html = open(A + 'template.html', encoding='utf-8').read()
html = html.replace('/*__ASTRA_CSS__*/', css).replace('__DATA__', json.dumps(DATA, ensure_ascii=False)).replace('<!--__PRED__-->', pred_html).replace('<!--__FEAT__-->', feat_html).replace('<!--__SA__-->', sa_html).replace('<!--__LEGEND__-->', legend)
open(A + 'index.html', 'w', encoding='utf-8').write(html)
print('index.html', len(html.encode('utf-8')), 'bytes;', 'calib', json.dumps(calib, ensure_ascii=False)[:900])

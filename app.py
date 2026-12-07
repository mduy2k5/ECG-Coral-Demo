"""ECG Studio production UI; all processing is supplied by the private core."""
from html import escape
from pathlib import Path
import json
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ECG Studio · RR & CORAL',page_icon=':material/monitor_heart:',
                   layout='wide',initial_sidebar_state='collapsed')
st.markdown(f"<style>{(ROOT/'ui.css').read_text(encoding='utf-8')}</style>",unsafe_allow_html=True)

import importlib.util
if importlib.util.find_spec('ecg_coral_core') is None:
    st.info('Dịch vụ xử lý ECG chưa sẵn sàng. Vui lòng thử lại sau.')
    st.stop()

from demo_flow import DEMO_SECONDS, prepare_patient
from pipeline import load_uploads
from training_jobs import TERMINAL, read_status, run_dir
from training_ui import (open_saved_run, restore_record, render_training_button,
                         render_prediction_timeline, render_live_timeline,
                         poll_training, show_details)
from prediction_chart import CLASS_COLORS, class_distribution

requested=st.query_params.get('run')
if requested and requested != st.session_state.get('training_run'):
    try:
        open_saved_run(requested)
    except (ValueError,OSError,KeyError,json.JSONDecodeError):
        st.warning('Không tìm thấy lượt chạy này. Bạn có thể nạp bản ghi mới.')
        st.query_params.pop('run',None)

current=st.session_state.get('training_run')
cfg=report=status=None
if current:
    try:
        cfg=json.loads((run_dir(current)/'config.json').read_text(encoding='utf-8'))
        status=read_status(current)
        if status['state']=='completed':
            report=json.loads((run_dir(current)/'result.json').read_text(encoding='utf-8'))
        if st.session_state.get('record') is None:
            restore_record(current,cfg,report)
    except (OSError,ValueError,KeyError,json.JSONDecodeError):
        st.warning('Dữ liệu lượt chạy không còn đầy đủ trên máy chủ. Hãy nạp lại bản ghi.')
        st.session_state.pop('training_run',None)
        st.query_params.pop('run',None)
        current=cfg=report=status=None
record=st.session_state.get('record')
detection=st.session_state.get('detection')
busy=bool(current and status and status['state'] not in TERMINAL)
stage='training' if busy else 'result' if report else 'error' if status and status['state']=='failed' else 'loaded' if record is not None else 'empty'
st.session_state.view_stage=stage


def reset_patient():
    active=st.session_state.get('training_run')
    if active and read_status(active)['state'] not in TERMINAL:
        return
    for key in ('training_run','record','detection','patient_files','patient_uploads'):
        st.session_state.pop(key,None)
    st.query_params.pop('run',None)


def steps(stage):
    active=1 if stage=='empty' else 3 if stage=='result' else 2
    labels=('Nạp bản ghi','Cấu hình mô hình','Khám phá kết quả')
    items=[]
    for n,label in enumerate(labels,1):
        state='done' if n<active else 'active' if n==active else ''
        items.append(f'<div class="flow-step {state}"><span>{n:02}</span>{label}</div>')
    st.markdown('<div class="flow-steps">'+''.join(items)+'</div>',unsafe_allow_html=True)


def upload_form(empty=False):
    with st.container(border=True,key='upload_panel'):
        if empty:
            st.markdown('<div class="section-kicker">01 / DỮ LIỆU ĐẦU VÀO</div>',unsafe_allow_html=True)
            st.subheader('Bắt đầu với một bản ghi ECG')
            st.caption('Chọn một file .hea và các file .dat của cùng một bệnh nhân. Đỉnh R được phát hiện tự động sau khi nạp.')
        with st.form('patient_upload',border=False):
            a,b,c=st.columns([3,1,1.1],vertical_alignment='bottom')
            uploads=a.file_uploader('Bản ghi ECG (.hea + .dat)',type=['hea','dat'],accept_multiple_files=True,
                                    max_upload_size=600,key='patient_uploads',disabled=busy,
                                    help='Chọn một file .hea và đủ file .dat được khai báo trong header. Bản ghi cần có đạo trình II.')
            seconds=b.selectbox('Thời lượng',DEMO_SECONDS,index=1,key='demo_seconds',disabled=busy,
                                 format_func=lambda s:'30 giây' if s==30 else '1 phút')
            submitted=c.form_submit_button('Nạp bản ghi',type='primary',width='stretch',disabled=busy)
        if submitted:
            try:
                if not uploads:
                    raise ValueError('Chọn file .hea và .dat của một bệnh nhân trước khi nạp.')
                if len({file.name for file in uploads})!=len(uploads):
                    raise ValueError('Có tên tệp trùng nhau. Chỉ chọn một bệnh nhân.')
                with st.spinner('Đang đọc ECG…'):
                    loaded=load_uploads({file.name:file.getvalue() for file in uploads},seconds)
                bar=st.progress(0.,text='Đang tự động phát hiện đỉnh R…')
                try:
                    found=prepare_patient(loaded,progress=lambda n:bar.progress(n,text='Đang tự động phát hiện đỉnh R…'))
                finally:
                    bar.empty()
                st.session_state.update(record=loaded,detection=found,
                    patient_files=sorted([file.name for file in uploads],key=lambda name:(not name.lower().endswith('.hea'),name)))
                st.session_state.record_revision=st.session_state.get('record_revision',0)+1
                st.session_state.pop('training_run',None)
                st.query_params.pop('run',None)
                st.session_state.patient_notice=f'Đã nạp {loaded.name} · {loaded.duration:g} giây · {len(found["peaks"])} đỉnh R.'
                st.rerun()
            except (ValueError,OSError) as exc:
                st.error(str(exc))
        st.caption('Mỗi lượt dùng 30 giây hoặc 1 phút ECG của một bệnh nhân.')


with st.container(key='product_header'):
    brand,tools=st.columns([6,1],vertical_alignment='center')
    brand.markdown('<div class="brand"><span class="brand-icon">∿</span><div>ECG Studio<small>RR &amp; DEEP CORAL</small></div></div>',unsafe_allow_html=True)
    with tools.popover('Thiết lập',icon=':material/tune:',width='stretch'):
        st.caption('BẢN GHI & HUẤN LUYỆN')
        st.button('Về màn hình bắt đầu',on_click=reset_patient,width='stretch',disabled=busy)
        st.caption('Mô hình được khởi tạo mới cho mỗi lượt. Không lưu checkpoint.')

badge='Đang huấn luyện' if busy else 'Đã có kết quả' if report else 'ECG bệnh nhân'
st.markdown('<div class="page-heading"><div><div class="section-kicker">PHÂN LOẠI NHỊP ECG LIÊN BỆNH NHÂN</div><h1>Từ tín hiệu đến từng nhịp tim</h1></div>'
            f'<span class="status-pill"><i></i>{badge}</span></div>',unsafe_allow_html=True)
steps(stage)
if stage=='empty':
    upload_form(empty=True)
    with st.container(key='welcome_panel'):
        st.markdown('<div class="welcome-wave"><svg viewBox="0 0 900 90" role="img" aria-label="Đường nét ECG trang trí">'
                    '<path d="M0 54 H140 L156 47 L173 54 H239 L255 64 L269 14 L285 77 L301 54 H350 Q375 20 400 54 H500 L516 47 L533 54 H599 L615 64 L629 14 L645 77 L661 54 H710 Q735 20 760 54 H900" fill="none" stroke="currentColor" stroke-width="2.2"/></svg></div>'
                    '<h3>Phân loại và quan sát từng nhịp ECG</h3><p>Dạng sóng &amp; STFT <b>→</b> CNN–Transformer <b>→</b> Nhóm nhịp N / S / V / F / Q</p>'
                    '<div class="feature-tags"><span>RR chuẩn hóa · Ngữ cảnh nhịp</span><span>Deep CORAL · Căn chỉnh đặc trưng</span></div>',unsafe_allow_html=True)
    st.stop()

notice=st.session_state.pop('patient_notice',None)
if notice:
    st.toast(notice)
name=cfg['target_record'] if cfg else record.name
duration=cfg['target_duration_seconds'] if cfg else record.duration
with st.container(key='record_strip'):
    a,b=st.columns([4,1],vertical_alignment='center')
    a.markdown(f'<div class="record-name"><span class="record-icon">∿</span><strong>{escape(name)}</strong><span class="record-subtitle">'
               +escape(' · '.join(st.session_state.get('patient_files',[])))+'</span></div>',unsafe_allow_html=True)
    with b.popover('Đổi bản ghi',icon=':material/upload_file:',width='stretch',disabled=busy):
        upload_form()
    peaks=detection['peaks'] if detection else []
    rr=float(np.median(np.diff(peaks))/record.fs*1000) if record is not None and len(peaks)>1 else None
    for cell,label,value in zip(st.columns(4),['Thời lượng','Đỉnh R','Đạo trình','RR trung vị'],
                                [f'{duration:g} giây',str(len(peaks)) if detection else '—','II',f'{rr:.0f} ms' if rr is not None else '—']):
        cell.markdown(f'<div class="record-stat"><span>{label}</span><strong>{value}</strong></div>',unsafe_allow_html=True)

if busy:
    poll_training(current)
elif stage=='error':
    st.error(status['message'])
elif status and status['state']=='cancelled':
    st.info('Lượt train đã dừng. Bạn có thể cấu hình và chạy lại.')
with st.container(key='analysis_actions'):
    a,b,c=st.columns([2.5,1,1.3],vertical_alignment='center')
    hint=f'Đã gán nhãn {report["target_beats"]} nhịp' if report else 'Đỉnh R đã sẵn sàng để phân loại.'
    a.markdown('<div class="panel-title">Tín hiệu &amp; nhãn nhịp</div>'+f'<div class="panel-hint">{hint}</div>',unsafe_allow_html=True)
    if b.button('Chi tiết',icon=':material/analytics:',width='stretch',disabled=busy):
        show_details(current)
    with c:
        if record is not None:
            render_training_button(record,detection,disabled=busy)
if report:
    render_prediction_timeline(run_dir(current),cfg,report)
elif record is not None and detection is not None:
    render_live_timeline(record,detection)
if report:
    st.markdown('<div class="distribution-heading"><strong>Phân bố nhãn</strong><span>Tỷ lệ nhịp được dự đoán · Không thể hiện độ chính xác</span></div>',unsafe_allow_html=True)
    for col,item in zip(st.columns(5),class_distribution(report['predictions'])):
        label,count,percentage=item['label'],item['count'],item['percentage']
        color=CLASS_COLORS[label]
        col.markdown(f'<div class="class-card" style="--class-color:{color}"><span>Nhóm {label}</span><div class="class-card-values"><strong>{count}<small> nhịp</small></strong><b>{percentage:.1f}<small>%</small></b></div></div>',unsafe_allow_html=True)
st.markdown('<div class="page-footer">ECG Studio · Nghiên cứu RR–CORAL<span>Không dùng để chẩn đoán</span></div>',unsafe_allow_html=True)

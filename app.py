import streamlit as st
import subprocess
import tempfile
import os
import re
import hmac
import cv2
import numpy as np
from PIL import Image
import replicate
from openai import OpenAI
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="随身视频预处理站", page_icon="🎬", layout="centered")


# ==================== 访问密码 ====================
# 密码保存在 Streamlit 的 Secrets 里（APP_PASSWORD），不要写进代码，因为 GitHub 仓库是公开的。
def check_password():
    if st.session_state.get("_authed"):
        return True
    try:
        correct = str(st.secrets["APP_PASSWORD"])
    except Exception:
        st.error("尚未设置访问密码：请在 Streamlit 应用的 Secrets 中添加 APP_PASSWORD。")
        return False
    st.title("🔒 请输入访问密码")
    pwd = st.text_input("访问密码", type="password", placeholder="输入后按回车")
    if pwd:
        if hmac.compare_digest(pwd.encode("utf-8"), correct.encode("utf-8")):
            st.session_state["_authed"] = True
            st.rerun()
        else:
            st.error("密码错误")
    return False


if not check_password():
    st.stop()


# ==================== 通用工具函数 ====================
def tmp_path(suffix):
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tf.close()
    return tf.name


def save_upload(uploaded, suffix=None):
    """把上传文件完整写入临时文件（同一文件只写一次，避免页面刷新时重复写大文件）。"""
    suffix = suffix or os.path.splitext(uploaded.name)[1] or ".mp4"
    cache = st.session_state.setdefault("_upload_cache", {})
    fid = getattr(uploaded, "file_id", None) or f"{uploaded.name}_{uploaded.size}"
    key = f"{fid}{suffix}"
    p = cache.get(key)
    if p and os.path.exists(p):
        return p
    p = tmp_path(suffix)
    with open(p, "wb") as f:
        f.write(uploaded.getbuffer())
    cache[key] = p
    return p


def run_ffmpeg(args):
    p = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args,
        capture_output=True, text=True
    )
    if p.returncode != 0:
        st.error("ffmpeg 处理失败，错误信息如下：")
        st.code(p.stderr[-1500:])
        return False
    return True


ENC_ARGS = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]


def ensure_mp4(uploaded):
    """云端模型要求 mp4，非 mp4 先转码。"""
    p = save_upload(uploaded)
    if p.lower().endswith(".mp4"):
        return p
    cache = st.session_state.setdefault("_upload_cache", {})
    key = f"mp4:{p}"
    q = cache.get(key)
    if q and os.path.exists(q):
        return q
    q = tmp_path(".mp4")
    if run_ffmpeg(["-i", p, "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                   "-pix_fmt", "yuv420p", "-c:a", "aac", q]):
        cache[key] = q
        return q
    return None


def to_wav(uploaded):
    """任意音频/视频 -> wav"""
    p = save_upload(uploaded)
    out = tmp_path(".wav")
    if run_ffmpeg(["-i", p, "-vn", "-ar", "44100", "-ac", "2", out]):
        return out
    return None


def video_info(path):
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, n


def set_result(key, value):
    st.session_state[f"res_{key}"] = value


def show_result(key, label, fname, kind="video", mime="video/mp4"):
    """显示结果（保存在 session_state 里，点下载按钮刷新页面后也不会消失）。"""
    v = st.session_state.get(f"res_{key}")
    if not v:
        return
    if isinstance(v, str) and v.startswith("http"):
        if kind == "audio":
            st.audio(v)
        else:
            st.video(v)
        st.markdown(f"### [⬇️ {label}]({v})")
    elif os.path.exists(v):
        if kind == "audio":
            st.audio(v)
        else:
            st.video(v)
        with open(v, "rb") as f:
            st.download_button(f"⬇️ {label}", f, fname, mime, key=f"dl_{key}", use_container_width=True)


def output_to_url(out):
    if isinstance(out, (list, tuple)):
        out = out[0]
    return getattr(out, "url", None) or str(out)


def run_replicate(model, params, file_keys=()):
    """调用 Replicate；file_keys 里的参数当作本地文件路径打开上传。"""
    handles = {}
    try:
        p = dict(params)
        for k in file_keys:
            if p.get(k):
                handles[k] = open(p[k], "rb")
                p[k] = handles[k]
        p = {k: v for k, v in p.items() if v is not None and v != ""}
        return output_to_url(replicate.run(model, input=p))
    finally:
        for h in handles.values():
            h.close()


# ==================== 页面头部 & 侧边栏 ====================
st.title("🎬 自媒体视频预处理站")
st.caption("电脑 & 手机浏览器通用 | 本地 ffmpeg 免费功能 + 云端 GPU AI 功能")

with st.sidebar:
    st.header("🔑 API 密钥设置")
    llm_provider = st.selectbox("选择大模型 (文案/辅助)", ["DeepSeek", "通义千问 (Qwen)"])
    llm_key = st.text_input(f"{llm_provider} API Key", type="password")

    st.divider()
    replicate_token = st.text_input("Replicate Token (AI去水印/超清/对口型/数字人)", type="password", placeholder="r8_...")
    if replicate_token:
        os.environ["REPLICATE_API_TOKEN"] = replicate_token
    st.info("💡 抽帧、降噪、去闪烁、补帧、智能裁剪、音频降噪均在本地用 ffmpeg 完成，无需 API Key。")


def need_token():
    if not replicate_token:
        st.error("请先在左上角打开侧边栏，填入 Replicate API Token！")
        return False
    return True


tabs = st.tabs([
    "✨ AI去水印", "🎞️ 抽帧", "🖼️ 画质提升", "✂️ 智能裁剪",
    "🔊 音频降噪", "👄 AI对口型", "🧑‍💼 数字人", "✍️ AI文案"
])
tab_wm, tab_drop, tab_q, tab_crop, tab_aud, tab_lip, tab_avatar, tab_copy = tabs

# ==================== 1. AI 无痕去水印 ====================
with tab_wm:
    st.subheader("AI 无痕去水印（直接在画面上拖出红框即可）")
    wm_file = st.file_uploader("选择视频", type=["mp4", "mov"], key="wm")
    st.caption("视频越长、分辨率越高，云端处理越慢、费用越高，建议 1080P 以下的短视频。")

    if wm_file:
        video_path = ensure_mp4(wm_file)
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()

        if ret:
            orig_h, orig_w, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bg_img = Image.fromarray(frame_rgb)

            canvas_w = min(orig_w, 680)
            scale_ratio = orig_w / canvas_w
            canvas_h = int(orig_h / scale_ratio)

            st.info("👇 **操作方法**：直接在下方图片上按住鼠标（或手指）拖动，画一个红框把水印完全罩住（画错了点画布左下角垃圾桶清空重画）。")

            canvas_result = st_canvas(
                fill_color="rgba(255, 0, 0, 0.35)",
                stroke_width=2,
                stroke_color="#FF0000",
                background_image=bg_img,
                update_streamlit=True,
                height=canvas_h,
                width=canvas_w,
                drawing_mode="rect",
                key="wm_canvas",
            )

            if st.button("🚀 开始 AI 无痕去水印", type="primary", use_container_width=True):
                if not need_token():
                    pass
                elif canvas_result.json_data is None or len(canvas_result.json_data["objects"]) == 0:
                    st.warning("请先在画面上拖动鼠标画出一个红框罩住水印！")
                else:
                    with st.spinner("云端 GPU 正在逐帧修复画面，请耐心等待..."):
                        mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                        for obj in canvas_result.json_data["objects"]:
                            left = int(obj["left"] * scale_ratio)
                            top = int(obj["top"] * scale_ratio)
                            w_box = int(obj["width"] * obj["scaleX"] * scale_ratio)
                            h_box = int(obj["height"] * obj["scaleY"] * scale_ratio)
                            x1, y1 = max(0, left), max(0, top)
                            x2, y2 = min(orig_w, left + w_box), min(orig_h, top + h_box)
                            mask[y1:y2, x1:x2] = 255

                        mask_path = tmp_path(".png")
                        cv2.imwrite(mask_path, mask)
                        try:
                            url = run_replicate(
                                "sczhou/propainter:d27b104c512c56749864319b04f3d6731f8236f631d5263f80f5807479893d7d",
                                {"video": video_path, "mask": mask_path, "fp16": True},
                                file_keys=("video", "mask"),
                            )
                            set_result("wm", url)
                            st.success("✅ 去水印完成！")
                        except Exception as e:
                            st.error(f"处理失败：{e}")
    show_result("wm", "保存无水印视频", "no_watermark.mp4")

# ==================== 2. 抽帧 (音画绝对同步版) ====================
with tab_drop:
    st.subheader("自动抽帧（音画严格同步）")
    fps_file = st.file_uploader("上传视频", type=["mp4", "mov", "mkv"], key="fps")

    if fps_file:
        in_path = save_upload(fps_file)
        drop_level = st.selectbox("抽帧强度选择", [
            "轻度抽帧（每秒抽掉约 3 帧，肉眼几乎无感，防搬运推荐）",
            "中度抽帧（每秒抽掉约 6 帧，轻微抽帧感）",
            "重度抽帧（每秒抽掉约 10 帧，明显定格抽帧感）"
        ])
        mid_fps = 27 if "轻度" in drop_level else (24 if "中度" in drop_level else 20)

        if st.button("⚡ 执行音画同步抽帧", type="primary", use_container_width=True):
            out_path = tmp_path("_drop.mp4")
            with st.spinner("处理中，保持口型绝对同步..."):
                ok = run_ffmpeg(["-i", in_path, "-vf", f"fps={mid_fps},fps=30",
                                 "-crf", "21"] + ENC_ARGS + [out_path])
            if ok:
                set_result("drop", out_path)
                st.success("✅ 抽帧完成！总时长与口型已完全锁定对齐。")
    show_result("drop", "下载抽帧视频", "dropped_sync.mp4")

# ==================== 3. 画质提升 ====================
with tab_q:
    st.subheader("画质提升：降噪 · 去闪烁 · 补帧 · 放大 · 锐化")
    q_file = st.file_uploader("上传视频（体积不限，受服务器内存/磁盘限制）", type=["mp4", "mov", "mkv"], key="q")

    if q_file:
        q_in = save_upload(q_file)
        qw, qh, qfps, qn = video_info(q_in)
        st.caption(f"原视频：{qw}x{qh}，{qfps:.1f} fps，共 {qn} 帧")

        st.markdown("#### 🛠️ 本地快速处理（ffmpeg，免费，可多选叠加）")
        c1, c2 = st.columns(2)
        with c1:
            do_deflicker = st.checkbox("去闪烁（修复亮度忽明忽暗）", value=False)
            dn_level = st.selectbox("降噪", ["不降噪", "轻度", "中度", "强度"], index=0)
            do_interp = st.checkbox("补帧（光流，速度较慢）", value=False)
            target_fps = st.selectbox("补帧目标帧率", [30, 48, 60], index=2, disabled=not do_interp)
        with c2:
            up_factor = st.selectbox("放大倍数（补分辨率，Lanczos 非 AI）", ["不放大", "1.5 倍", "2 倍"], index=0)
            sharp_level = st.selectbox("锐化", ["不锐化", "轻度", "中度", "强度"], index=0)
            q_crf = st.slider("输出清晰度 (越小越清，推荐 18-21)", 14, 28, 19)

        if st.button("🖼️ 执行本地画质处理", type="primary", use_container_width=True):
            filters = []
            if do_deflicker:
                filters.append("deflicker=mode=pm:size=5")
            dn_map = {"轻度": "hqdn3d=2:1.5:3:2.5", "中度": "hqdn3d=4:3:6:4.5", "强度": "hqdn3d=8:6:10:8"}
            if dn_level in dn_map:
                filters.append(dn_map[dn_level])
            if do_interp:
                filters.append(f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
            if up_factor != "不放大":
                f = 1.5 if "1.5" in up_factor else 2
                filters.append(f"scale=trunc(iw*{f}/2)*2:trunc(ih*{f}/2)*2:flags=lanczos")
            sh_map = {"轻度": "unsharp=5:5:0.5:5:5:0.0", "中度": "unsharp=5:5:0.9:5:5:0.0", "强度": "unsharp=5:5:1.4:5:5:0.0"}
            if sharp_level in sh_map:
                filters.append(sh_map[sharp_level])

            if not filters:
                st.warning("请至少选择一项处理。")
            else:
                filters.append("format=yuv420p")
                out_path = tmp_path("_enhanced.mp4")
                with st.spinner("处理中，补帧/放大/长视频会比较慢，请不要关闭页面..."):
                    ok = run_ffmpeg(["-i", q_in, "-vf", ",".join(filters), "-crf", str(q_crf)] + ENC_ARGS + [out_path])
                if ok:
                    set_result("q_local", out_path)
                    st.success("✅ 本地画质处理完成！")
        show_result("q_local", "下载画质提升视频", "enhanced.mp4")

        st.divider()
        st.markdown("#### ☁️ AI 超清（云端 GPU，效果远好于本地放大，按次计费）")
        cloud_model = st.radio("选择云端模型", [
            "FLUX Video Upscale（画质最好；限 mp4 / 50MB / 20 秒 / 2K 以内）",
            "P-Video Upscale（可同时提升分辨率 + AI 补帧）"
        ])

        if "FLUX" in cloud_model:
            f1, f2 = st.columns(2)
            with f1:
                flux_scale = st.slider("放大倍数", 1.5, 3.0, 2.0, 0.5)
            with f2:
                flux_creativity = st.selectbox(
                    "模式", [0, 1],
                    format_func=lambda x: "0 精准（人脸/产品，忠实原画）" if x == 0 else "1 创意（风景/纹理，补充更多细节）"
                )
            flux_prompt = st.text_input("画面描述（可选，帮助模型补细节）", placeholder="例如：大阪街头，夜景，清晰的霓虹灯招牌")
            if q_file.size > 50 * 1024 * 1024:
                st.warning("当前视频超过 50MB，此模型可能拒绝处理，可改用 P-Video Upscale 或先裁剪视频。")
        else:
            p1, p2, p3 = st.columns(3)
            with p1:
                pr_res = st.selectbox("目标分辨率", ["720p", "1080p", "1440p", "2160p"], index=1)
            with p2:
                pr_fps = st.slider("目标帧率", 15, 60, 30)
            with p3:
                pr_fast = st.checkbox("快速模式", value=True)

        if st.button("☁️ 开始 AI 超清", use_container_width=True):
            if need_token():
                mp4_in = ensure_mp4(q_file)
                if mp4_in:
                    with st.spinner("云端 GPU 处理中，通常需要几分钟..."):
                        try:
                            if "FLUX" in cloud_model:
                                url = run_replicate(
                                    "black-forest-labs/flux-video-upscale",
                                    {"input_video": mp4_in, "upscale_factor": flux_scale,
                                     "creativity": flux_creativity, "prompt": flux_prompt},
                                    file_keys=("input_video",),
                                )
                            else:
                                url = run_replicate(
                                    "prunaai/p-video-upscale",
                                    {"video": mp4_in, "target_resolution": pr_res,
                                     "target_fps": pr_fps, "go_fast": pr_fast},
                                    file_keys=("video",),
                                )
                            set_result("q_cloud", url)
                            st.success("✅ AI 超清完成！")
                        except Exception as e:
                            st.error(f"处理失败：{e}")
        show_result("q_cloud", "下载 AI 超清视频", "ai_upscaled.mp4")

# ==================== 4. 智能裁剪 ====================
RATIOS = {
    "9:16 竖屏（抖音/视频号/小红书）": (9, 16, 1080, 1920),
    "16:9 横屏（B站/YouTube）": (16, 9, 1920, 1080),
    "1:1 方形": (1, 1, 1080, 1080),
    "4:5 竖版（小红书/Instagram）": (4, 5, 1080, 1350),
}


def detect_face_center(path, samples=24):
    """均匀抽样若干帧检测人脸，返回 (中心x, 中心y, 检出帧数, 抽样帧数)。"""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(n - 1, 0), samples).astype(int)
    xs, ys, total = [], [], 0
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        total += 1
        s = min(1.0, 640 / fr.shape[1])
        small = cv2.resize(fr, None, fx=s, fy=s) if s < 1 else fr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(faces):
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            xs.append((x + w / 2) / s)
            ys.append((y + h / 2) / s)
    cap.release()
    if not xs:
        return None, None, 0, total
    return float(np.median(xs)), float(np.median(ys)), len(xs), total


def compute_crop(W, H, rw, rh, cx, cy):
    r = rw / rh
    if W / H > r:
        ch, cw = H, int(H * r)
    else:
        cw, ch = W, int(W / r)
    cw -= cw % 2
    ch -= ch % 2
    x = int(min(max(cx - cw / 2, 0), W - cw))
    y = int(min(max(cy - ch / 2, 0), H - ch))
    return cw, ch, x - x % 2, y - y % 2


with tab_crop:
    st.subheader("智能裁剪（改画幅跟随人脸 / 自动去黑边）")
    crop_file = st.file_uploader("上传视频", type=["mp4", "mov", "mkv"], key="crop")

    if crop_file:
        c_in = save_upload(crop_file)
        W, H, _, _ = video_info(c_in)
        st.caption(f"原视频：{W}x{H}")
        crop_mode = st.radio("裁剪方式", ["👤 人脸/主体跟随裁剪（改画幅）", "⬛ 自动检测并裁掉黑边"])

        if "人脸" in crop_mode:
            ratio_name = st.selectbox("目标画幅", list(RATIOS.keys()))
            scale_out = st.checkbox("缩放到标准尺寸（如竖屏 1080x1920）", value=True)

        if st.button("✂️ 开始智能裁剪", type="primary", use_container_width=True):
            out_path = tmp_path("_crop.mp4")
            vf = None
            with st.spinner("分析画面中..."):
                if "人脸" in crop_mode:
                    rw, rh, tw, th = RATIOS[ratio_name]
                    cx, cy, found, total = detect_face_center(c_in)
                    if cx is None:
                        st.warning("没有检测到人脸，已改为居中裁剪。")
                        cx, cy = W / 2, H / 2
                    else:
                        st.info(f"在 {total} 个抽样帧中有 {found} 帧检测到人脸，已按人脸位置裁剪。")
                    cw, ch, x, y = compute_crop(W, H, rw, rh, cx, cy)
                    vf = f"crop={cw}:{ch}:{x}:{y}"
                    if scale_out:
                        vf += f",scale={tw}:{th}:flags=lanczos"
                    vf += ",setsar=1,format=yuv420p"
                else:
                    p = subprocess.run(
                        ["ffmpeg", "-hide_banner", "-i", c_in, "-t", "10",
                         "-vf", "cropdetect=limit=24:round=2:reset=0", "-f", "null", "-"],
                        capture_output=True, text=True
                    )
                    m = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", p.stderr)
                    if not m:
                        st.warning("没有检测到可裁剪的黑边。")
                    else:
                        cw, ch, x, y = map(int, m[-1])
                        if cw == W and ch == H:
                            st.info("画面没有黑边，无需裁剪。")
                        else:
                            st.info(f"检测到有效画面区域：{cw}x{ch}，位置 ({x}, {y})")
                            vf = f"crop={cw}:{ch}:{x}:{y},setsar=1,format=yuv420p"
            if vf:
                with st.spinner("裁剪编码中..."):
                    ok = run_ffmpeg(["-i", c_in, "-vf", vf, "-crf", "19"] + ENC_ARGS + [out_path])
                if ok:
                    set_result("crop", out_path)
                    st.success("✅ 裁剪完成！")
    show_result("crop", "下载裁剪后的视频", "smart_crop.mp4")

# ==================== 5. 音频降噪 ====================
with tab_aud:
    st.subheader("音频降噪（人声更干净）")
    aud_file = st.file_uploader("上传视频或音频", type=["mp4", "mov", "mkv", "mp3", "wav", "m4a"], key="aud")

    if aud_file:
        a_in = save_upload(aud_file)
        is_video = os.path.splitext(aud_file.name)[1].lower() in (".mp4", ".mov", ".mkv")
        nr = st.slider("降噪强度 (dB，越大越干净，但过大会让人声发闷)", 6, 30, 12)
        a1, a2 = st.columns(2)
        with a1:
            use_hp = st.checkbox("去除低频嗡嗡声 (80Hz 以下)", value=True)
        with a2:
            use_norm = st.checkbox("响度标准化（音量更均匀）", value=False)

        if st.button("🔊 开始音频降噪", type="primary", use_container_width=True):
            af = []
            if use_hp:
                af.append("highpass=f=80")
            af.append(f"afftdn=nr={nr}:nf=-40")
            if use_norm:
                af.append("loudnorm=I=-16:TP=-1.5:LRA=11")
            af_chain = ",".join(af)
            with st.spinner("处理中..."):
                if is_video:
                    out_path = tmp_path("_denoise.mp4")
                    ok = run_ffmpeg(["-i", a_in, "-af", af_chain, "-c:v", "copy",
                                     "-c:a", "aac", "-b:a", "192k", out_path])
                else:
                    out_path = tmp_path("_denoise.wav")
                    ok = run_ffmpeg(["-i", a_in, "-vn", "-af", af_chain, out_path])
            if ok:
                set_result("aud", out_path)
                st.session_state["res_aud_kind"] = "video" if is_video else "audio"
                st.success("✅ 音频降噪完成！画面未重新编码，画质无损。" if is_video else "✅ 音频降噪完成！")

    if st.session_state.get("res_aud_kind") == "audio":
        show_result("aud", "下载降噪音频", "denoised.wav", kind="audio", mime="audio/wav")
    else:
        show_result("aud", "下载降噪视频", "denoised.mp4")

# ==================== 6. AI 对口型 ====================
with tab_lip:
    st.subheader("AI 对口型（给视频换一段新配音，嘴型自动对上）")
    st.caption("人物需要正脸清晰、露出嘴部。请仅使用本人或已获授权的视频与声音。")
    lip_video = st.file_uploader("上传视频（有人脸说话的画面）", type=["mp4", "mov", "mkv"], key="lip_v")
    lip_audio = st.file_uploader("上传新的配音（音频，或带声音的视频）", type=["mp3", "wav", "m4a", "aac", "mp4"], key="lip_a")

    l1, l2 = st.columns(2)
    with l1:
        lip_model = st.selectbox("模型", ["sync/lipsync-2", "sync/lipsync-2-pro"],
                                 format_func=lambda m: "Lipsync-2（标准）" if m == "sync/lipsync-2" else "Lipsync-2 Pro（更高质量，更贵）")
        lip_sync_mode = st.selectbox("音视频时长不一致时", ["loop", "bounce", "cut_off", "silence", "remap"],
                                     format_func=lambda m: {"loop": "循环视频", "bounce": "来回播放视频", "cut_off": "按短的截断",
                                                            "silence": "补静音", "remap": "拉伸/压缩视频匹配音频"}[m])
    with l2:
        lip_temp = st.slider("嘴型表现力", 0.0, 1.0, 0.5, 0.1)
        lip_active = st.checkbox("自动识别当前说话人（多人画面，仅 Pro）", value=False,
                                 disabled=(lip_model != "sync/lipsync-2-pro"))

    if st.button("👄 开始 AI 对口型", type="primary", use_container_width=True):
        if not need_token():
            pass
        elif not lip_video or not lip_audio:
            st.warning("请同时上传视频和配音。")
        else:
            with st.spinner("准备文件并上传云端..."):
                v_path = ensure_mp4(lip_video)
                a_path = to_wav(lip_audio)
            if v_path and a_path:
                with st.spinner("云端 GPU 正在对口型，通常需要几分钟..."):
                    try:
                        params = {"video": v_path, "audio": a_path,
                                  "sync_mode": lip_sync_mode, "temperature": lip_temp}
                        if lip_model == "sync/lipsync-2-pro" and lip_active:
                            params["active_speaker"] = True
                        url = run_replicate(lip_model, params, file_keys=("video", "audio"))
                        set_result("lip", url)
                        st.success("✅ 对口型完成！")
                    except Exception as e:
                        st.error(f"处理失败：{e}")
    show_result("lip", "下载对口型视频", "lipsync.mp4")

# ==================== 7. 数字人 ====================
with tab_avatar:
    st.subheader("数字人（一张人像照片 + 一段声音 → 会说话的视频）")
    st.caption("请仅使用本人或已获授权的肖像与声音，不要冒用他人形象。")
    av_img = st.file_uploader("上传人像照片（正脸、清晰）", type=["jpg", "jpeg", "png", "webp"], key="av_img")
    if av_img:
        st.image(av_img, width=240)

    av_mode = st.radio("声音来源", ["🎤 上传我自己的配音", "⌨️ 输入文字让 AI 配音"], horizontal=True)
    av_audio, av_script = None, ""
    if "上传" in av_mode:
        av_audio = st.file_uploader("上传配音音频", type=["mp3", "wav", "m4a", "aac"], key="av_audio")
    else:
        av_script = st.text_area("数字人要说的话（原文，一字不改地念出来）")

    av_prompt = st.text_input("画面/动作描述（可选）", value="The person is talking.")

    if st.button("🧑‍💼 生成数字人视频", type="primary", use_container_width=True):
        if not need_token():
            pass
        elif not av_img:
            st.warning("请先上传人像照片。")
        elif "上传" in av_mode and not av_audio:
            st.warning("请上传配音音频。")
        elif "输入" in av_mode and not av_script.strip():
            st.warning("请输入要说的话。")
        else:
            img_path = save_upload(av_img)
            a_path = to_wav(av_audio) if av_audio else None
            if ("输入" in av_mode) or a_path:
                with st.spinner("云端 GPU 生成数字人视频中，通常需要几分钟..."):
                    try:
                        params = {"image": img_path, "video_prompt": av_prompt}
                        file_keys = ["image"]
                        if a_path:
                            params["audio"] = a_path
                            file_keys.append("audio")
                        else:
                            params["voice_script"] = av_script
                        url = run_replicate("prunaai/p-video-avatar", params, file_keys=tuple(file_keys))
                        set_result("avatar", url)
                        st.success("✅ 数字人视频生成完成！")
                    except Exception as e:
                        st.error(f"处理失败：{e}")
    show_result("avatar", "下载数字人视频", "avatar.mp4")

# ==================== 8. AI 爆款文案助手 ====================
with tab_copy:
    st.subheader("自媒体标题 & 话题标签生成")
    topic = st.text_area("简单描述你的视频内容（例如：日本大阪街头偶遇超治愈流浪猫）")
    if st.button("💡 生成爆款标题与标签", type="primary", use_container_width=True):
        if not llm_key:
            st.error(f"请先在左上角侧边栏填入 {llm_provider} 的 API Key！")
        elif not topic.strip():
            st.warning("请先输入视频内容描述。")
        else:
            with st.spinner(f"正在调用 {llm_provider} 创作中..."):
                try:
                    if llm_provider == "DeepSeek":
                        client = OpenAI(api_key=llm_key, base_url="https://api.deepseek.com")
                        model_name = "deepseek-chat"
                    else:
                        client = OpenAI(
                            api_key=llm_key,
                            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                        )
                        model_name = "qwen-plus"

                    prompt = (
                        f"我要发布一条自媒体短视频，内容是：{topic}\n\n"
                        "请帮我生成：\n"
                        "1. 5 个吸引眼球的爆款标题（每个 25 字以内，风格各不相同）\n"
                        "2. 10 个适合抖音/小红书/视频号的话题标签（以 # 开头）\n"
                        "3. 一段 50 字以内的简短视频简介\n"
                        "直接输出结果，不要多余的解释。"
                    )
                    resp = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": "你是一位资深的自媒体运营专家，擅长撰写爆款标题和话题标签。"},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.9,
                    )
                    st.markdown(resp.choices[0].message.content)
                except Exception as e:
                    st.error(f"生成失败：{e}")

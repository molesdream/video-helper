import streamlit as st
import subprocess
import tempfile
import os
import cv2
import numpy as np
from PIL import Image
import replicate
from openai import OpenAI
from streamlit_drawable_canvas import st_canvas


def save_upload(uploaded, suffix):
    """把上传文件完整写入临时文件并关闭，返回路径。"""
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tf.write(uploaded.getbuffer())
    tf.close()
    return tf.name


st.set_page_config(page_title="随身视频预处理站", page_icon="🎬", layout="centered")
st.title("🎬 自媒体视频预处理站")
st.caption("电脑 & 手机浏览器通用 | 云端算力不占本地硬盘")

with st.sidebar:
    st.header("🔑 API 密钥设置")
    llm_provider = st.selectbox("选择大模型 (文案/辅助)", ["DeepSeek", "通义千问 (Qwen)"])
    llm_key = st.text_input(f"{llm_provider} API Key", type="password")

    st.divider()
    replicate_token = st.text_input("Replicate Token (AI无痕去水印)", type="password", placeholder="r8_...")
    if replicate_token:
        os.environ["REPLICATE_API_TOKEN"] = replicate_token
    st.info("💡 抽帧、补帧与规格统一功能无需任何 API Key，直接免费使用。")

tab1, tab2, tab3, tab4 = st.tabs(["✨ AI去水印", "🎞️ 抽帧/补帧", "📐 规格统一", "✍️ AI文案"])

# ==================== 1. AI 无痕去水印 ====================
with tab1:
    st.subheader("AI 无痕去水印（直接在画面上拖出红框即可）")
    wm_file = st.file_uploader("选择视频 (建议 1080P 以下，50MB 以内)", type=["mp4", "mov"], key="wm")

    if wm_file:
        video_path = save_upload(wm_file, ".mp4")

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
                if not replicate_token:
                    st.error("请先在左上角打开侧边栏，填入 Replicate API Token！")
                elif canvas_result.json_data is None or len(canvas_result.json_data["objects"]) == 0:
                    st.warning("请先在画面上拖动鼠标画出一个红框罩住水印！")
                else:
                    with st.spinner("云端 GPU 正在逐帧修复画面，约需 30-60 秒..."):
                        mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                        for obj in canvas_result.json_data["objects"]:
                            left = int(obj["left"] * scale_ratio)
                            top = int(obj["top"] * scale_ratio)
                            w_box = int(obj["width"] * obj["scaleX"] * scale_ratio)
                            h_box = int(obj["height"] * obj["scaleY"] * scale_ratio)
                            x1, y1 = max(0, left), max(0, top)
                            x2, y2 = min(orig_w, left + w_box), min(orig_h, top + h_box)
                            mask[y1:y2, x1:x2] = 255

                        mask_path = tempfile.NamedTemporaryFile(delete=False, suffix=".png").name
                        cv2.imwrite(mask_path, mask)
                        try:
                            with open(video_path, "rb") as vf, open(mask_path, "rb") as mf:
                                output_url = replicate.run(
                                    "sczhou/propainter:d27b104c512c56749864319b04f3d6731f8236f631d5263f80f5807479893d7d",
                                    input={"video": vf, "mask": mf, "fp16": True}
                                )
                            output_url = str(output_url)
                            st.success("✅ 去水印完成！")
                            st.video(output_url)
                            st.markdown(f"### [⬇️ 点击保存无水印视频到手机/电脑]({output_url})")
                        except Exception as e:
                            st.error(f"处理失败：{e}")

# ==================== 2. 抽帧 / 补帧 (音画绝对同步版) ====================
with tab2:
    st.subheader("自动抽帧（音画严格同步） / 自动补帧")
    fps_file = st.file_uploader("上传视频", type=["mp4", "mov", "mkv"], key="fps")

    if fps_file:
        in_path = save_upload(fps_file, ".mp4")

        mode = st.radio("处理模式", ["自动抽帧（丢弃部分冗余帧并自动补齐时间戳，口型100%对齐）", "自动补帧（提升至高帧率更丝滑）"])
        if "抽帧" in mode:
            drop_level = st.selectbox("抽帧强度选择", [
                "轻度抽帧（每秒抽掉约 3 帧，肉眼几乎无感，防搬运推荐）",
                "中度抽帧（每秒抽掉约 6 帧，轻微抽帧感）",
                "重度抽帧（每秒抽掉约 10 帧，明显定格抽帧感）"
            ])
            mid_fps = 27 if "轻度" in drop_level else (24 if "中度" in drop_level else 20)

            if st.button("⚡ 执行音画同步抽帧", type="primary", use_container_width=True):
                out_path = tempfile.NamedTemporaryFile(delete=False, suffix="_drop.mp4").name
                with st.spinner("云端处理中，保持口型绝对同步..."):
                    subprocess.run([
                        "ffmpeg", "-y", "-i", in_path,
                        "-vf", f"fps={mid_fps},fps=30",
                        "-c:v", "libx264", "-crf", "21", "-preset", "veryfast",
                        "-c:a", "aac", "-b:a", "192k", out_path
                    ])
                st.success("✅ 抽帧完成！总时长与口型已完全锁定对齐。")
                with open(out_path, "rb") as f:
                    st.download_button("⬇️ 下载抽帧视频", f, "dropped_sync.mp4", "video/mp4", use_container_width=True)
        else:
            target_fps = st.selectbox("目标帧率", [30, 60], index=1)
            if st.button("✨ 执行补帧", type="primary", use_container_width=True):
                out_path = tempfile.NamedTemporaryFile(delete=False, suffix="_interp.mp4").name
                with st.spinner("光流补帧计算中，请耐心等待..."):
                    subprocess.run([
                        "ffmpeg", "-y", "-i", in_path,
                        "-vf", f"minterpolate=fps={target_fps}:mi_mode=blend",
                        "-c:v", "libx264", "-crf", "21", "-preset", "veryfast",
                        "-c:a", "aac", "-b:a", "192k", out_path
                    ])
                with open(out_path, "rb") as f:
                    st.download_button("⬇️ 下载补帧视频", f, f"interp_{target_fps}fps.mp4", "video/mp4", use_container_width=True)

# ==================== 3. 规格统一化 (强制横竖屏转换版) ====================
with tab3:
    st.subheader("一键统一视频规格（强制转换横屏/竖屏 & 1080P 以下）")
    std_files = st.file_uploader("可同时选多个素材批量处理", type=["mp4", "mov", "mkv", "avi", "ts"], accept_multiple_files=True, key="std")

    res_choice = st.selectbox("目标分辨率与比例", [
        "1920x1080 (16:9 横屏 1080P)",
        "1280x720 (16:9 横屏 720P)",
        "1080x1920 (9:16 竖屏 1080P)",
        "720x1280 (9:16 竖屏 720P)"
    ])
    fit_mode = st.selectbox("竖屏变横屏（或比例不一致）时如何处理？", [
        "保留完整画面 + 左右/上下加黑边",
        "自动居中放大裁剪填满画面（无黑边）"
    ])
    c_a, c_b = st.columns(2)
    with c_a:
        out_fps = st.selectbox("统一帧率", [30, 60], index=0)
    with c_b:
        crf_val = st.slider("清晰度 (越小越清，推荐21)", 18, 28, 21)

    if std_files and st.button("🔄 开始批量标准化", type="primary", use_container_width=True):
        target_w, target_h = map(int, res_choice.split(" ")[0].split("x"))
        if "黑边" in fit_mode:
            scale_filter = (
                f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=decrease,"
                f"pad=w={target_w}:h={target_h}:x=(ow-iw)/2:y=(oh-ih)/2:color=black,"
                f"setsar=1"
            )
        else:
            scale_filter = (
                f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=increase,"
                f"crop=w={target_w}:h={target_h},"
                f"setsar=1"
            )
        vf_chain = f"{scale_filter},fps={out_fps},format=yuv420p"

        for idx, file in enumerate(std_files):
            with st.spinner(f"正在转换 ({idx+1}/{len(std_files)}): {file.name}..."):
                t_in_path = save_upload(file, os.path.splitext(file.name)[1] or ".mp4")
                t_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                subprocess.run([
                    "ffmpeg", "-y", "-i", t_in_path,
                    "-vf", vf_chain,
                    "-metadata:s:v:0", "rotate=0",
                    "-c:v", "libx264", "-crf", str(crf_val), "-preset", "veryfast",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100", t_out
                ])
                with open(t_out, "rb") as f:
                    st.download_button(
                        f"⬇️ 下载：{os.path.splitext(file.name)[0]}_标准.mp4",
                        f.read(), f"{os.path.splitext(file.name)[0]}_标准.mp4", "video/mp4",
                        key=f"dl_{idx}", use_container_width=True
                    )
        st.success("🎉 全部转换完成，可直接导入剪映！")

# ==================== 4. AI 爆款文案助手 ====================
with tab4:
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

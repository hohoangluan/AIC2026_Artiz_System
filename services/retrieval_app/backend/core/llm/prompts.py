"""Prompt cho Gemini. Tách khỏi code gọi API để chỉnh câu chữ mà không đụng logic.

Nguyên tắc chung của cả hai prompt: bắt model trả JSON thuần, không giải thích.
Output đi thẳng vào pipeline nên mọi câu dẫn thừa đều là rác phải bóc.
"""

# Vì sao cần rewrite: encoder là SigLIP so400m — model tiếng Anh, huấn luyện trên
# alt-text ảnh. Nó khớp tốt với cụm mô tả thị giác ngắn và cụ thể, khớp kém với
# câu tiếng Việt dài kể chuyện. Kiểm chứng thực tế trên bộ dữ liệu này: cùng một
# ý, bản tiếng Anh cho điểm cosine cao hơn hẳn bản tiếng Việt.
#
# ⚠️ Rewrite CHỈ được dịch + đổi cách diễn đạt, TUYỆT ĐỐI không thêm ngữ cảnh
# (2026-08-11, theo yêu cầu người dùng). Bản cũ bảo model "isolate distinct
# visual aspects" và cho phép nêu "clothing, colours, setting, camera angle" —
# gặp câu ngắn thì nó tự bịa ra một cảnh cụ thể ("a young man running outdoors
# on a street during daytime" từ "một người đang chạy"). Bịa như vậy làm hẹp
# tập khớp về đúng cái cảnh model tưởng tượng ra và đẩy frame đúng ra khỏi top.
# Sửa prompt thì PHẢI đổi chuỗi version trong core/llm/rewrite.py, nếu không
# cache Mongo vẫn trả kết quả của prompt cũ.
REWRITE_QUERY = """You translate search queries for a SigLIP image-text retrieval model.

ABSOLUTE RULE: the rewrite must mean EXACTLY what the user wrote — no more, no less. \
You are a translator, not a scene writer.

Never add: people, objects, actions, settings, places, colours, clothing, time of day, \
weather, camera angles, emotions, counts, or any other attribute the user did not write.
Never remove anything the user did write.

The only changes you may make:
- Translate to English (output English only, even if the input is Vietnamese).
- Phrase it as a short visual description of one video frame, dropping only \
search filler such as "tìm cảnh", "video có", "hình ảnh".

Example — input "một người đang chạy":
- CORRECT: "a person running"
- WRONG: "a young man running outdoors on a street during daytime" (invented \
gender, age, location, time of day)

Produce {n} variants that differ ONLY in wording or synonyms for the same content. \
If you cannot reach {n} variants without adding information, return fewer.

Return JSON only, no explanation:
{{"queries": ["...", "..."]}}

Input description:
{description}"""


# VQA phải bám vào ảnh. Ràng buộc quan trọng nhất là cho phép model nói "không
# biết": đáp án bịa vẫn chiếm một dòng trong giỏ 100 dòng và không bao giờ đúng,
# nên thà bỏ trống còn hơn.
ANSWER_QUESTION = """You are looking at consecutive frames from one moment in a video.

Answer the question using ONLY what you can see in these frames.

Rules:
- If the frames do not contain enough information, set "answer" to "" and \
"confidence" to 0. Do not guess.
- Keep the answer as short as possible: a number, a colour, a name, a short phrase.
- Answer in {lang}.
- "confidence" is 0.0 to 1.0, how certain you are from the frames alone.

Return JSON only, no explanation:
{{"answer": "...", "confidence": 0.0}}

Question:
{question}"""

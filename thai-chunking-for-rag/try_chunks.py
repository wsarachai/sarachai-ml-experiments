from chunking import pack, sentences, words

text = "นักศึกษาส่งรายงานภายในวันศุกร์ ถ้าส่งช้าจะถูกหักคะแนนวันละห้าคะแนน อาจารย์รับไฟล์ PDF เท่านั้น"

for name, units, overlap in [
    ("characters", list(text), 0),
    ("words", words(text), 0),
    ("words + overlap", words(text), 12),
    ("sentences", sentences(text), 0),
]:
    print(name)
    for start, end in pack(units, size=40, overlap=overlap):
        print("  |" + text[start:end] + "|")

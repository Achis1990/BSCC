from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.evidence import build_evidence_view, paginate_evidence


def run() -> None:
    matches = [
        {
            "match_type": "exact",
            "similarity": 1.0,
            "a_text": "本项目技术方案采用统一数据底座。",
            "b_text": "本项目技术方案采用统一数据底座。",
            "a_position": {"block_id": "a1"},
            "b_position": {"block_id": "b1"},
            "is_boilerplate": False,
        },
        {
            "match_type": "exact",
            "similarity": 1.0,
            "a_text": "本项目技术方案采用统一数据底座。",
            "b_text": "本项目技术方案采用统一数据底座。",
            "a_position": {"block_id": "a1"},
            "b_position": {"block_id": "b1"},
            "is_boilerplate": False,
        },
        {
            "match_type": "exact",
            "similarity": 1.0,
            "a_text": "招标文件要求的服务期限为一年。",
            "b_text": "招标文件要求的服务期限为一年。",
            "a_position": {"block_id": "a2"},
            "b_position": {"block_id": "b2"},
            "is_boilerplate": True,
        },
        {
            "match_type": "rewrite",
            "similarity": 0.9,
            "a_text": "短",
            "b_text": "短",
            "a_position": {"block_id": "a3"},
            "b_position": {"block_id": "b3"},
            "is_boilerplate": False,
        },
    ]

    view = build_evidence_view(matches, min_chars=5)
    assert view["total_raw"] == 4, view
    assert view["boilerplate_excluded"] == 1, view
    assert view["short_excluded"] == 1, view
    assert view["total"] == 1, view
    assert view["items"][0]["occurrences"] == 2, view["items"]

    page = paginate_evidence(view, offset=0, limit=1)
    assert len(page["items"]) == 1
    assert page["has_more"] is False
    print(view)


if __name__ == "__main__":
    run()

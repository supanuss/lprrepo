from __future__ import annotations

import re
from typing import Any


class ThaiPlateScorer:
    def __init__(self) -> None:
        self.patterns = [
            ("car_new", re.compile(r"^\d[ก-ฮ]{2}\d{4}$"), 1.00, "DLLDDDD"),
            ("car_std", re.compile(r"^[ก-ฮ]{2}\d{4}$"), 0.95, "LLDDDD"),
            ("car_short4", re.compile(r"^[ก-ฮ]\d{4}$"), 0.85, "LDDDD"),
            ("car_short3", re.compile(r"^[ก-ฮ]{2}\d{3}$"), 0.80, "LLDDD"),
            ("moto_flex", re.compile(r"^[ก-ฮ]{1,3}\d{1,4}$"), 0.80, "L{1,3}D{1,4}"),
            ("truck_code_hyphen", re.compile(r"^\d{2}-\d{4}$"), 0.98, "DD-DDDD"),
            ("truck_code_nosym", re.compile(r"^\d{6}$"), 0.95, "DDDDDD"),
            ("truck_code_space", re.compile(r"^\d{2}\s?\d{4}$"), 0.95, "DDDDDD"),
        ]
        self.signature_targets = {
            "car_new": "DLLDDDD",
            "car_std": "LLDDDD",
            "car_short": "LDDDD",
            "moto": "LLDDDD",
            "truck_hyphen": "DD-DDDD",
            "truck_plain": "DDDDDD",
        }
        self.known_provinces = None

    @staticmethod
    def _char_signature(text: str) -> str:
        signature = []
        for character in text:
            if "ก" <= character <= "ฮ":
                signature.append("L")
            elif character.isdigit():
                signature.append("D")
            else:
                signature.append("X")
        return "".join(signature)

    @staticmethod
    def _levenshtein(left: str, right: str) -> int:
        distance = list(range(len(right) + 1))
        for index_left, char_left in enumerate(left, 1):
            previous, distance[0] = distance[0], index_left
            for index_right, char_right in enumerate(right, 1):
                current = min(
                    distance[index_right] + 1,
                    distance[index_right - 1] + 1,
                    previous + (char_left != char_right),
                )
                previous, distance[index_right] = distance[index_right], current
        return distance[-1]

    @staticmethod
    def _normalize_plate_text(text: str) -> str:
        normalized = (text or "").strip()
        return normalized.replace(" ", "").replace("-", "").replace("_", "")

    def score(self, raw_text: str, province: str | None = None, vehicle_type: str | None = None) -> dict[str, Any]:
        text = self._normalize_plate_text(raw_text)
        signature = self._char_signature(text)

        def pattern_iter():
            if vehicle_type == "truck":
                for item in self.patterns:
                    if item[0].startswith("truck"):
                        yield item
                for item in self.patterns:
                    if item[0] in ("car_std", "car_short4"):
                        yield item
            else:
                yield from self.patterns

        best: dict[str, Any] = {"score": 0.0, "matched_pattern": None, "details": {}}
        for name, regex, weight, _ in pattern_iter():
            if regex.match(text):
                base = 100.0 * weight
                bonus = 0.0
                digits = sum(character.isdigit() for character in text)
                if digits in (4, 6):
                    bonus += 3.0
                if province:
                    bonus += 2.0
                    if self.known_provinces and province in self.known_provinces:
                        bonus += 3.0
                score = min(base + bonus, 100.0)
                if score > best["score"]:
                    best = {
                        "score": score,
                        "matched_pattern": name,
                        "details": {
                            "mode": "regex_exact",
                            "text": text,
                            "signature": signature,
                            "digits": digits,
                            "bonus": bonus,
                            "weight": weight,
                        },
                    }

        if best["score"] >= 1e-6:
            return best

        signature_no_x = signature.replace("X", "")
        if vehicle_type == "truck":
            target_items = [
                ("truck_hyphen", self.signature_targets["truck_hyphen"]),
                ("truck_plain", self.signature_targets["truck_plain"]),
                ("car_std", self.signature_targets["car_std"]),
                ("car_short", self.signature_targets["car_short"]),
            ]
        else:
            target_items = list(self.signature_targets.items())

        for name, target in target_items:
            distance = self._levenshtein(signature_no_x, target)
            similarity = max(0.0, 1.0 - (distance / max(1, len(target))))

            if str(name).startswith("truck"):
                weight = 0.90
            elif name in ("car_new", "car_std"):
                weight = 0.85
            else:
                weight = 0.75

            base = 100.0 * weight * (0.35 + 0.65 * similarity)
            x_penalty = signature.count("X") * 5.0
            province_bonus = 2.0 if province else 0.0
            score = max(0.0, min(base - x_penalty + province_bonus, 95.0))

            if score > best["score"]:
                best = {
                    "score": score,
                    "matched_pattern": f"similar:{name}",
                    "details": {
                        "mode": "signature_similarity",
                        "text": text,
                        "signature": signature,
                        "signature_no_x": signature_no_x,
                        "target": target,
                        "lev_dist": distance,
                        "x_penalty": x_penalty,
                        "prov_bonus": province_bonus,
                        "weight": weight,
                    },
                }

        return best

#!/usr/bin/env python3
"""Build quantized u64 CDF tables for Honey Encryption DTE and export held-out splits."""

from __future__ import annotations

import hashlib
import json
import math
import random
import struct
from pathlib import Path
from typing import Sequence

SEED = 20261220
MAGIC = b"LKDTE001"
U64_TOTAL_MASS = 1 << 64
U64_MAX = U64_TOTAL_MASS - 1
WEIGHT_SCALE = 1 << 64
MAX_PASSWORD_TABLE_SIZE = 16384
MAX_STR_LEN = 64

FIRST_NAMES: list[str] = [
    "james", "mary", "robert", "patricia", "john", "jennifer", "michael", "linda",
    "david", "elizabeth", "william", "barbara", "richard", "susan", "joseph", "jessica",
    "thomas", "sarah", "charles", "karen", "christopher", "lisa", "daniel", "nancy",
    "matthew", "betty", "anthony", "margaret", "mark", "sandra", "donald", "ashley",
    "steven", "kimberly", "paul", "emily", "andrew", "donna", "joshua", "michelle",
    "kenneth", "carol", "kevin", "amanda", "brian", "dorothy", "george", "melissa",
    "timothy", "deborah", "ronald", "stephanie", "edward", "rebecca", "jason", "sharon",
    "jeffrey", "laura", "ryan", "cynthia", "jacob", "kathleen", "gary", "amy",
    "nicholas", "angela", "eric", "shirley", "jonathan", "anna", "stephen", "brenda",
    "larry", "pamela", "justin", "emma", "scott", "nicole", "brandon", "helen",
    "benjamin", "samantha", "samuel", "katherine", "raymond", "christine", "gregory", "debra",
    "frank", "rachel", "alexander", "carolyn", "patrick", "janet", "jack", "catherine",
    "dennis", "maria", "jerry", "heather", "tyler", "diane", "aaron", "ruth",
    "jose", "julie", "adam", "olivia", "nathan", "joyce", "henry", "virginia",
    "douglas", "victoria", "zachary", "kelly", "peter", "lauren", "kyle", "christina",
    "noah", "joan", "ethan", "evelyn", "jeremy", "judith", "walter", "megan",
]

LAST_NAMES: list[str] = [
    "smith", "johnson", "williams", "brown", "jones", "garcia", "miller", "davis",
    "rodriguez", "martinez", "hernandez", "lopez", "gonzalez", "wilson", "anderson", "thomas",
    "taylor", "moore", "jackson", "martin", "lee", "perez", "thompson", "white",
    "harris", "sanchez", "clark", "ramirez", "lewis", "robinson", "walker", "young",
    "allen", "king", "wright", "scott", "torres", "nguyen", "hill", "flores",
    "green", "adams", "nelson", "baker", "hall", "rivera", "campbell", "mitchell",
    "carter", "roberts", "gomez", "phillips", "evans", "turner", "diaz", "parker",
    "cruz", "edwards", "collins", "reyes", "stewart", "morris", "morales", "murphy",
    "cook", "rogers", "gutierrez", "ortiz", "morgan", "cooper", "peterson", "bailey",
    "reed", "kelly", "howard", "ramos", "kim", "cox", "ward", "richardson",
    "watson", "brooks", "chavez", "wood", "james", "bennett", "gray", "mendoza",
    "ruiz", "hughes", "price", "alvarez", "castillo", "sanders", "patel", "myers",
    "long", "ross", "foster", "jimenez", "powell", "jenkins", "perry", "russell",
    "sullivan", "bell", "coleman", "butler", "henderson", "barnes", "gonzales", "fisher",
    "vasquez", "simmons", "romero", "jordan", "patterson", "alexander", "hamilton", "graham",
    "reynolds", "griffin", "wallace", "moreno", "west", "cole", "hayes", "bryant",
]

HANDLES: list[str] = [
    "alex", "sam", "chris", "jordan", "taylor", "morgan", "casey", "riley",
    "dev", "admin", "user", "coder", "hacker", "gamer", "ninja", "shadow",
    "wolf", "tiger", "dragon", "phoenix", "falcon", "hawk", "eagle", "bear",
    "fox", "lynx", "viper", "cobra", "shark", "raven", "owl", "panther",
    "pixel", "byte", "cyber", "neo", "zero", "alpha", "beta", "omega",
    "delta", "sigma", "nova", "astro", "cosmo", "orbit", "lunar", "solar",
    "spark", "blaze", "storm", "frost", "flash", "volt", "pulse", "echo",
    "ghost", "phantom", "specter", "knight", "ranger", "scout", "hunter", "sniper",
    "ace", "king", "queen", "duke", "baron", "chief", "boss", "captain",
    "wizard", "mage", "sage", "monk", "rogue", "bard", "druid", "titan",
    "atlas", "zeus", "apollo", "orion", "thor", "loki", "odin", "ares",
    "lucky", "happy", "sunny", "chill", "cool", "wild", "swift", "brave",
    "blue", "red", "dark", "gold", "silver", "iron", "steel", "jade",
    "ruby", "amber", "onyx", "cobalt", "crimson", "emerald", "sapphire", "ivory",
    "coffee", "mocha", "latte", "espresso", "mango", "kiwi", "peach", "berry",
    "sky", "ocean", "river", "mountain", "forest", "desert", "valley", "canyon",
]

EMAIL_DOMAINS_WITH_WEIGHTS: list[tuple[str, float]] = [
    ("gmail.com", 45.0),
    ("yahoo.com", 12.0),
    ("outlook.com", 12.0),
    ("hotmail.com", 8.0),
    ("icloud.com", 6.0),
    ("proton.me", 4.0),
    ("protonmail.com", 3.0),
    ("live.com", 2.0),
    ("aol.com", 1.5),
    ("mail.com", 1.5),
    ("fastmail.com", 1.2),
    ("yandex.com", 1.0),
    ("zoho.com", 0.9),
    ("gmx.com", 0.7),
    ("me.com", 0.6),
    ("msn.com", 0.6),
]


def quantize_weights_u64(
    weights: Sequence[float | int],
    total_mass: int = U64_TOTAL_MASS,
) -> list[int]:
    """Quantize positive weights into exact positive integers summing to total_mass."""
    n = len(weights)
    if n == 0:
        raise ValueError("weights must be non-empty")
    if total_mass < n:
        raise ValueError(f"total_mass ({total_mass}) must be >= len(weights) ({n})")

    scaled: list[int] = []
    for w in weights:
        if w <= 0 or not math.isfinite(float(w)):
            raise ValueError(f"all weights must be finite and positive, got {w}")
        scaled.append(max(1, int(round(float(w) * WEIGHT_SCALE))))

    total_scaled = sum(scaled)
    rem_mass = total_mass - n

    alloc = [0] * n
    remainders: list[tuple[int, int]] = []
    for i, sw in enumerate(scaled):
        q, r = divmod(sw * rem_mass, total_scaled)
        alloc[i] = 1 + q
        remainders.append((r, -i))

    leftover = total_mass - sum(alloc)
    if leftover < 0 or leftover >= n:
        raise AssertionError(f"unexpected leftover mass: {leftover}")

    if leftover > 0:
        remainders.sort(reverse=True)
        for k in range(leftover):
            idx = -remainders[k][1]
            alloc[idx] += 1

    if sum(alloc) != total_mass:
        raise AssertionError("quantized weights do not sum to total_mass")
    if any(a < 1 for a in alloc):
        raise AssertionError("quantized weight < 1 encountered")

    return alloc


def weights_to_cdf(int_weights: Sequence[int]) -> list[int]:
    """Convert positive integer widths summing to 2^64 into inclusive u64 upper bounds."""
    if not int_weights:
        raise ValueError("int_weights must be non-empty")
    cdf: list[int] = []
    acc = -1
    for w in int_weights:
        if w < 1:
            raise ValueError(f"weight must be >= 1, got {w}")
        acc += w
        cdf.append(acc)
    verify_cdf(cdf, "weights_to_cdf")
    return cdf


def verify_cdf(cdf: Sequence[int], name: str) -> None:
    """Assert exact u64 partition invariants: strict monotonicity, full coverage, no gaps."""
    if not cdf:
        raise AssertionError(f"{name}: empty CDF")
    if cdf[0] < 0 or cdf[0] > U64_MAX:
        raise AssertionError(f"{name}: invalid cdf[0]={cdf[0]}")
    if cdf[-1] != U64_MAX:
        raise AssertionError(f"{name}: cdf[-1]={cdf[-1]} != U64_MAX")

    total_width = cdf[0] + 1
    if total_width < 1:
        raise AssertionError(f"{name}: initial interval width < 1")

    for i in range(1, len(cdf)):
        if cdf[i] <= cdf[i - 1]:
            raise AssertionError(
                f"{name}: non-monotonic CDF at index {i}: {cdf[i - 1]} -> {cdf[i]}"
            )
        if cdf[i] > U64_MAX:
            raise AssertionError(f"{name}: cdf[{i}] exceeds U64_MAX")
        width = cdf[i] - cdf[i - 1]
        if width < 1:
            raise AssertionError(f"{name}: interval width < 1 at index {i}")
        total_width += width

    if total_width != U64_TOTAL_MASS:
        raise AssertionError(
            f"{name}: sum of interval widths {total_width} != 2^64"
        )


def verify_string_table(
    entries: Sequence[tuple[int, bytes]],
    name: str,
    expected_sentinels: int = 0,
) -> None:
    """Verify CDF invariants and uniqueness of non-sentinel strings."""
    cdf = [c for c, _ in entries]
    verify_cdf(cdf, name)

    seen: set[bytes] = set()
    sentinel_count = 0
    for _, raw in entries:
        if len(raw) == 0:
            sentinel_count += 1
            continue
        if len(raw) > MAX_STR_LEN:
            raise AssertionError(f"{name}: string exceeds {MAX_STR_LEN} bytes")
        if raw in seen:
            raise AssertionError(f"{name}: duplicate string {raw!r}")
        seen.add(raw)

    if sentinel_count != expected_sentinels:
        raise AssertionError(
            f"{name}: expected {expected_sentinels} sentinels, found {sentinel_count}"
        )


def load_domains(path: Path) -> tuple[list[tuple[int, str]], dict[str, int]]:
    """Load, normalize, filter, and deduplicate Tranco domains keeping lowest rank."""
    raw_lines = 0
    filtered_out = 0
    duplicates_removed = 0
    best_by_domain: dict[str, int] = {}

    with path.open("rb") as f:
        for raw_line in f:
            raw_lines += 1
            stripped = raw_line.strip()
            if not stripped:
                filtered_out += 1
                continue
            try:
                line = stripped.decode("ascii")
            except UnicodeDecodeError:
                filtered_out += 1
                continue
            if "," not in line:
                filtered_out += 1
                continue
            rank_str, domain_str = line.split(",", 1)
            try:
                rank = int(rank_str.strip())
            except ValueError:
                filtered_out += 1
                continue
            if rank < 1:
                filtered_out += 1
                continue
            domain = domain_str.strip().lower()
            if not (1 <= len(domain) <= MAX_STR_LEN):
                filtered_out += 1
                continue
            if not all(0x21 <= ord(c) <= 0x7E for c in domain):
                filtered_out += 1
                continue

            if domain in best_by_domain:
                duplicates_removed += 1
                if rank < best_by_domain[domain]:
                    best_by_domain[domain] = rank
            else:
                best_by_domain[domain] = rank

    deduped = sorted(((rank, domain) for domain, rank in best_by_domain.items()))
    stats = {
        "raw_lines": raw_lines,
        "filtered_out": filtered_out,
        "duplicates_removed": duplicates_removed,
        "unique_valid": len(deduped),
    }
    return deduped, stats


def load_passwords(path: Path) -> tuple[list[tuple[int, str]], dict[str, int]]:
    """Load, filter, and deduplicate RockYou passwords keeping earliest occurrence."""
    raw_lines = 0
    filtered_out = 0
    duplicates_removed = 0
    seen: set[str] = set()
    deduped: list[tuple[int, str]] = []

    with path.open("rb") as f:
        for raw_line in f:
            raw_lines += 1
            pw_bytes = raw_line.rstrip(b"\r\n")
            if not (1 <= len(pw_bytes) <= MAX_STR_LEN):
                filtered_out += 1
                continue
            if not all(0x20 <= b <= 0x7E for b in pw_bytes):
                filtered_out += 1
                continue
            pw = pw_bytes.decode("ascii")
            if pw in seen:
                duplicates_removed += 1
                continue
            seen.add(pw)
            deduped.append((raw_lines, pw))

    stats = {
        "raw_lines": raw_lines,
        "filtered_out": filtered_out,
        "duplicates_removed": duplicates_removed,
        "unique_valid": len(deduped),
    }
    return deduped, stats


def deterministic_split_80_20(
    items: Sequence[tuple[int, str]],
    seed: int,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Split items 80/20 deterministically while preserving rank order in each split."""
    n = len(items)
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)

    split_idx = (n * 80) // 100
    train_indices = sorted(indices[:split_idx])
    heldout_indices = sorted(indices[split_idx:])

    train = [items[i] for i in train_indices]
    heldout = [items[i] for i in heldout_indices]

    train_keys = {val for _, val in train}
    heldout_keys = {val for _, val in heldout}
    overlap = train_keys & heldout_keys
    if overlap:
        raise AssertionError(f"train/held-out overlap detected: {len(overlap)} items")

    return train, heldout


def build_zipf_string_table(
    strings: Sequence[str],
    alpha: float,
    name: str,
) -> list[tuple[int, bytes]]:
    """Build a 100%-coverage Zipf-weighted string CDF table."""
    weights = [1.0 / ((i + 1) ** alpha) for i in range(len(strings))]
    int_weights = quantize_weights_u64(weights, U64_TOTAL_MASS)
    cdf = weights_to_cdf(int_weights)
    entries = [(c, s.encode("ascii")) for c, s in zip(cdf, strings)]
    verify_string_table(entries, name, expected_sentinels=0)
    return entries


def build_domains_table(
    train_domains: Sequence[tuple[int, str]],
) -> list[tuple[int, bytes]]:
    """Build domains CDF table: 95% Zipf(0.85) over train domains + 5% OOV sentinel."""
    mass_domains, mass_oov = quantize_weights_u64([95, 5], U64_TOTAL_MASS)
    raw_weights = [1.0 / (rank ** 0.85) for rank, _ in train_domains]
    domain_int_weights = quantize_weights_u64(raw_weights, mass_domains)
    all_weights = domain_int_weights + [mass_oov]
    cdf = weights_to_cdf(all_weights)

    entries = [(c, dom.encode("ascii")) for c, (_, dom) in zip(cdf[:-1], train_domains)]
    entries.append((cdf[-1], b""))
    verify_string_table(entries, "domains", expected_sentinels=1)
    return entries


def build_passwords_table(
    train_passwords: Sequence[tuple[int, str]],
) -> list[tuple[int, bytes]]:
    """Build passwords CDF table: 65% Zipf(0.80) top 16384 + 30% random + 5% OOV."""
    selected = train_passwords[:MAX_PASSWORD_TABLE_SIZE]
    mass_dict, mass_rand, mass_oov = quantize_weights_u64([65, 30, 5], U64_TOTAL_MASS)
    raw_weights = [1.0 / (rank ** 0.80) for rank, _ in selected]
    pw_int_weights = quantize_weights_u64(raw_weights, mass_dict)
    all_weights = pw_int_weights + [mass_rand, mass_oov]
    cdf = weights_to_cdf(all_weights)

    entries = [(c, pw.encode("ascii")) for c, (_, pw) in zip(cdf[:-2], selected)]
    entries.append((cdf[-2], b""))
    entries.append((cdf[-1], b""))
    verify_string_table(entries, "passwords", expected_sentinels=2)
    return entries


def build_email_domains_table() -> list[tuple[int, bytes]]:
    """Build realistic email provider domain CDF table."""
    domains = [d for d, _ in EMAIL_DOMAINS_WITH_WEIGHTS]
    weights = [w for _, w in EMAIL_DOMAINS_WITH_WEIGHTS]
    int_weights = quantize_weights_u64(weights, U64_TOTAL_MASS)
    cdf = weights_to_cdf(int_weights)
    entries = [(c, d.encode("ascii")) for c, d in zip(cdf, domains)]
    verify_string_table(entries, "email_domains", expected_sentinels=0)
    return entries


def build_username_mode_cdf() -> list[int]:
    """Build 4-entry username mode CDF: 55% / 25% / 15% / 5%."""
    int_weights = quantize_weights_u64([55, 25, 15, 5], U64_TOTAL_MASS)
    cdf = weights_to_cdf(int_weights)
    verify_cdf(cdf, "username_mode_cdf")
    return cdf


def build_vault_count_cdf() -> list[int]:
    """Build 33-entry vault count CDF over 0..=32 peaked around 8..20 entries."""
    mu = 14.0
    sigma = 6.0
    floor_weight = 0.02
    weights = [
        floor_weight + math.exp(-0.5 * (((k - mu) / sigma) ** 2))
        for k in range(33)
    ]
    int_weights = quantize_weights_u64(weights, U64_TOTAL_MASS)
    cdf = weights_to_cdf(int_weights)
    verify_cdf(cdf, "vault_count_cdf")
    return cdf


def serialize_tables(
    output_path: Path,
    string_tables: Sequence[Sequence[tuple[int, bytes]]],
    u64_tables: Sequence[Sequence[int]],
) -> int:
    """Serialize all CDF tables to little-endian binary format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf.extend(MAGIC)

    for table in string_tables:
        buf.extend(struct.pack("<I", len(table)))
        for cdf_hi, raw in table:
            buf.extend(struct.pack("<QH", cdf_hi, len(raw)))
            buf.extend(raw)

    for cdf in u64_tables:
        buf.extend(struct.pack("<I", len(cdf)))
        for cdf_hi in cdf:
            buf.extend(struct.pack("<Q", cdf_hi))

    output_path.write_bytes(buf)
    return len(buf)


def verify_binary_file(
    bin_path: Path,
    expected_string_counts: Sequence[int],
    expected_u64_counts: Sequence[int],
) -> None:
    """Read back dte_tables.bin and verify framing, counts, and CDF invariants."""
    data = bin_path.read_bytes()
    offset = 0

    if data[:8] != MAGIC:
        raise AssertionError(f"invalid magic header: {data[:8]!r}")
    offset += 8

    string_names = [
        "domains",
        "passwords",
        "first_names",
        "last_names",
        "handles",
        "email_domains",
    ]
    expected_sentinels = [1, 2, 0, 0, 0, 0]

    for name, exp_count, exp_sent in zip(
        string_names, expected_string_counts, expected_sentinels
    ):
        (count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        if count != exp_count:
            raise AssertionError(f"{name}: count {count} != expected {exp_count}")
        entries: list[tuple[int, bytes]] = []
        for _ in range(count):
            cdf_hi, str_len = struct.unpack_from("<QH", data, offset)
            offset += 10
            raw = data[offset : offset + str_len]
            if len(raw) != str_len:
                raise AssertionError(f"{name}: truncated string payload")
            offset += str_len
            entries.append((cdf_hi, raw))
        verify_string_table(entries, f"bin:{name}", expected_sentinels=exp_sent)

    u64_names = ["username_mode_cdf", "vault_count_cdf"]
    for name, exp_count in zip(u64_names, expected_u64_counts):
        (count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        if count != exp_count:
            raise AssertionError(f"{name}: count {count} != expected {exp_count}")
        cdf = list(struct.unpack_from(f"<{count}Q", data, offset))
        offset += 8 * count
        verify_cdf(cdf, f"bin:{name}")

    if offset != len(data):
        raise AssertionError(
            f"trailing bytes in binary file: parsed {offset}, total {len(data)}"
        )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    tranco_path = repo_root / "paper" / "dataset" / "tranco_top10k.csv"
    rockyou_path = repo_root / "paper" / "dataset" / "rockyou_75.txt"
    heldout_dir = repo_root / "paper" / "tests" / "heldout_split"
    bin_path = repo_root / "password-manager" / "assets" / "dte_tables.bin"

    domains_all, domain_stats = load_domains(tranco_path)
    passwords_all, password_stats = load_passwords(rockyou_path)

    domains_train, domains_heldout = deterministic_split_80_20(domains_all, SEED)
    passwords_train, passwords_heldout = deterministic_split_80_20(passwords_all, SEED)

    # Export held-out split files with deterministic LF endings.
    heldout_dir.mkdir(parents=True, exist_ok=True)
    domains_heldout_path = heldout_dir / "domains_heldout.csv"
    passwords_heldout_path = heldout_dir / "passwords_heldout.txt"
    metadata_path = heldout_dir / "metadata.json"

    with domains_heldout_path.open("w", encoding="ascii", newline="\n") as f:
        for rank, domain in domains_heldout:
            f.write(f"{rank},{domain}\n")

    with passwords_heldout_path.open("w", encoding="ascii", newline="\n") as f:
        for _, pw in passwords_heldout:
            f.write(f"{pw}\n")

    # Build quantized CDF tables from training split only.
    domains_table = build_domains_table(domains_train)
    passwords_table = build_passwords_table(passwords_train)
    first_names_table = build_zipf_string_table(FIRST_NAMES, 0.85, "first_names")
    last_names_table = build_zipf_string_table(LAST_NAMES, 0.85, "last_names")
    handles_table = build_zipf_string_table(HANDLES, 0.85, "handles")
    email_domains_table = build_email_domains_table()

    username_mode_cdf = build_username_mode_cdf()
    vault_count_cdf = build_vault_count_cdf()

    string_tables = [
        domains_table,
        passwords_table,
        first_names_table,
        last_names_table,
        handles_table,
        email_domains_table,
    ]
    u64_tables = [username_mode_cdf, vault_count_cdf]

    total_bytes = serialize_tables(bin_path, string_tables, u64_tables)
    verify_binary_file(
        bin_path,
        [len(t) for t in string_tables],
        [len(c) for c in u64_tables],
    )

    metadata = {
        "seed": SEED,
        "magic": MAGIC.decode("ascii"),
        "domains": {
            **domain_stats,
            "train_count": len(domains_train),
            "heldout_count": len(domains_heldout),
            "table_entries": len(domains_table),
            "sentinels": 1,
        },
        "passwords": {
            **password_stats,
            "train_count": len(passwords_train),
            "heldout_count": len(passwords_heldout),
            "table_passwords": len(passwords_table) - 2,
            "table_entries": len(passwords_table),
            "sentinels": 2,
        },
        "auxiliary_tables": {
            "first_names": len(first_names_table),
            "last_names": len(last_names_table),
            "handles": len(handles_table),
            "email_domains": len(email_domains_table),
            "username_mode_cdf": len(username_mode_cdf),
            "vault_count_cdf": len(vault_count_cdf),
        },
        "outputs": {
            "dte_tables_bin_bytes": total_bytes,
            "dte_tables_bin_sha256": sha256_file(bin_path),
            "domains_heldout_sha256": sha256_file(domains_heldout_path),
            "passwords_heldout_sha256": sha256_file(passwords_heldout_path),
        },
    }

    with metadata_path.open("w", encoding="ascii", newline="\n") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    print("DTE table build complete and verified.")
    print(f"  SEED: {SEED}")
    print(
        f"  Domains: {domain_stats['unique_valid']} unique "
        f"({len(domains_train)} train, {len(domains_heldout)} held-out) "
        f"-> table entries: {len(domains_table)}"
    )
    print(
        f"  Passwords: {password_stats['unique_valid']} unique "
        f"({len(passwords_train)} train, {len(passwords_heldout)} held-out) "
        f"-> table entries: {len(passwords_table)}"
    )
    print(
        f"  Aux tables: first_names={len(first_names_table)}, "
        f"last_names={len(last_names_table)}, handles={len(handles_table)}, "
        f"email_domains={len(email_domains_table)}, "
        f"username_mode_cdf={len(username_mode_cdf)}, "
        f"vault_count_cdf={len(vault_count_cdf)}"
    )
    print(f"  Binary: {bin_path} ({total_bytes} bytes, sha256={metadata['outputs']['dte_tables_bin_sha256']})")


if __name__ == "__main__":
    main()

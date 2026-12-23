"""Universums-Bündel — ein vorgebautes Parquet je Universum statt 2.000 Einzel-Reads.

Anlass (2026-12-21): jeder Lauf auf ``us_top500_liquid_v2`` las je Papier eine
Datei aus R2 (``us_equities_resolved/instrument=…/data_0.parquet``), rund
1.400 Papiere in ~150 s. Die EODHD-Daten sind eingefroren — das Abo ist aus,
der Lake endet im September 2026 —, die Eingaben eines Universums ändern sich
also praktisch nie. Sie jedes Mal neu zusammenzusuchen ist reine Latenz.

**Was im Bündel steht: die Rohzeilen aus Schicht 2, nicht das Ergebnis.**
Bereinigung (Nullbars, Fortschreibung) und Adjustierung hängen vom
angefragten Fenster ab — ein Faktor ab dem Fensterende, eine Regel, die für die
ganze Reihe *im Fenster* abschaltet. Ein fertig adjustiertes Bündel wäre nur
für genau ein Fenster richtig. Das Bündel ersetzt deshalb nur die **Quelle**
des Kurs-Reads: dieselbe SQL-Abfrage läuft auf einer lokalen Datei statt auf
2.000 entfernten, alles danach ist unverändert. Damit gilt es für jedes
Fenster und für ``adjust=True`` wie ``False`` — ein Bündel je Universum und
Lake-Stand, nicht je Adjustierungsmodus.

Ablage im Lake::

    bundles/<universum>/<stand>-<menge>.parquet   zstd, nach instrument/date sortiert
    bundles/<universum>/<stand>-<menge>.json      Manifest, zuletzt geschrieben

``<stand>`` ist der **Lake-Stand** (`lake_stand`): die Versionen (Grösse + ETag
bzw. mtime) der Karte, des Materialisierungs-Markers und des Stempels, den
`resolve.materialise` nach jedem Schreiben setzt. Ändert sich eine Kursdatei,
ändert sich der Stempel, und kein altes Bündel passt mehr. ``<menge>`` ist der
Hash der enthaltenen Instrumente. Ein Bündel passt auf einen Lauf, wenn der
Stand gleich ist und es **alle** materialisierten Instrumente des Laufs enthält
(Obermenge — ein Lauf mit kürzerem Fenster löst oft weniger Papiere auf).

Auf dem Worker liegt das Bündel nach dem ersten Download auf der lokalen Platte
(``QUANTRACE_BUNDLE_DIR``, Default ``<tmp>/quantrace-bundles``) und bleibt dort,
solange die Replica lebt. Dasselbe gilt für die Actions-Zusammenfassungen
(`spiegeln`): sie sind universumsunabhängig und wurden bisher je Block neu
gelesen.

Schalter: ``QUANTRACE_BUNDLE=auto`` (Default: benutzen, sonst beim Laden
mitbauen), ``lesen`` (nur benutzen), ``aus`` (der Weg von vorher).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from quantrace import storage

log = logging.getLogger(__name__)

#: Erhöhen, wenn sich das Format ändert — alte Bündel passen dann nicht mehr.
FORMAT = 1
PREFIX = "bundles"
#: Unter so vielen Papieren lohnt sich weder Suche noch Bau: ein Korb aus 16
#: ETFs ist mit 16 Reads in einer Sekunde gelesen.
DEFAULT_MIN_PAPIERE = 200
DEFAULT_CACHE_MB = 3072
#: Zeilen je Row-Group. Klein genug, dass ein Block-Read über die
#: Min/Max-Statistik von ``instrument`` nur seine Gruppen anfasst.
ROW_GROUP = 131_072

#: Der Stempel, den `resolve.materialise` nach jedem Schreiben setzt.
STAND_PATH = "us_equities_resolved/_stand.json"


# ---------------------------------------------------------------------------
# Einstellungen
# ---------------------------------------------------------------------------
def modus() -> str:
    roh = os.environ.get("QUANTRACE_BUNDLE", "auto").strip().lower() or "auto"
    if roh not in {"auto", "lesen", "aus"}:
        log.warning("QUANTRACE_BUNDLE=%r unbekannt — auto.", roh)
        return "auto"
    return roh


def mindestzahl() -> int:
    try:
        return max(0, int(os.environ.get("QUANTRACE_BUNDLE_MIN", DEFAULT_MIN_PAPIERE)))
    except ValueError:
        return DEFAULT_MIN_PAPIERE


def cache_dir() -> Path:
    roh = os.environ.get("QUANTRACE_BUNDLE_DIR", "").strip()
    return Path(roh) if roh else Path(tempfile.gettempdir()) / "quantrace-bundles"


def cache_limit_bytes() -> int:
    try:
        mb = int(os.environ.get("QUANTRACE_BUNDLE_CACHE_MB", DEFAULT_CACHE_MB))
    except ValueError:
        mb = DEFAULT_CACHE_MB
    return max(0, mb) * 1024 * 1024


def _sicher(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "_"


# ---------------------------------------------------------------------------
# Versionen und Fingerabdruck
# ---------------------------------------------------------------------------
def datei_version(path: str) -> str:
    """Grösse + ETag (R2) bzw. Grösse + mtime (lokal). ``-`` wenn sie fehlt."""
    if path.startswith("s3://"):
        import fsspec

        fs, _, paths = fsspec.get_fs_token_paths(
            path, storage_options=storage._s3_storage_options()
        )
        try:
            fs.invalidate_cache(paths[0])
            info = fs.info(paths[0])
        except FileNotFoundError:
            return "-"
        etag = str(info.get("ETag") or info.get("etag") or info.get("LastModified") or "")
        return f"{info.get('size')}:{etag.strip(chr(34))}"
    p = Path(path)
    if not p.exists():
        return "-"
    st = p.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def lake_stand() -> str:
    """Kurzer Hash über alles, was den Inhalt von Schicht 2 festlegt."""
    from quantrace import resolve

    teile = {
        "format": FORMAT,
        "karte": datei_version(storage.cache_path(resolve.MANIFEST_PATH)),
        "bis": datei_version(storage.cache_path(resolve.MATERIALISED_THROUGH_PATH)),
        "stempel": datei_version(storage.cache_path(STAND_PATH)),
    }
    roh = json.dumps(teile, sort_keys=True).encode()
    return hashlib.sha256(roh).hexdigest()[:12]


def mengen_hash(instrumente: Iterable[str]) -> str:
    roh = "\n".join(sorted(set(instrumente))).encode()
    return hashlib.sha256(roh).hexdigest()[:12]


def fingerprint(stand: str, instrumente: Iterable[str]) -> str:
    return f"{stand}-{mengen_hash(instrumente)}"


def schreibe_stempel() -> None:
    """Nach jedem Schreiben in Schicht 2: alte Bündel passen danach nicht mehr."""
    stempel = {"geschrieben": datetime.now(UTC).isoformat(), "token": uuid.uuid4().hex}
    storage._write_text(storage.cache_path(STAND_PATH), json.dumps(stempel))


# ---------------------------------------------------------------------------
# Kopieren zwischen Lake und Platte
# ---------------------------------------------------------------------------
def _holen(remote: str, lokal: Path) -> None:
    """Datei aus dem Lake auf die Platte — atomar über ``.part``, gestreamt."""
    lokal.parent.mkdir(parents=True, exist_ok=True)
    zwischen = lokal.with_name(lokal.name + f".{uuid.uuid4().hex[:8]}.part")
    try:
        if remote.startswith("s3://"):
            import fsspec

            fs, _, paths = fsspec.get_fs_token_paths(
                remote, storage_options=storage._s3_storage_options()
            )
            fs.get(paths[0], str(zwischen))
        else:
            shutil.copyfile(remote, zwischen)
        zwischen.replace(lokal)
    finally:
        zwischen.unlink(missing_ok=True)


def _ablegen(lokal: Path, remote: str) -> None:
    if remote.startswith("s3://"):
        import fsspec

        fs, _, paths = fsspec.get_fs_token_paths(
            remote, storage_options=storage._s3_storage_options()
        )
        fs.put(str(lokal), paths[0])
        return
    ziel = Path(remote)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    zwischen = ziel.with_name(ziel.name + ".tmp")
    shutil.copyfile(lokal, zwischen)
    zwischen.replace(ziel)


def spiegeln(remote: str) -> str:
    """Lokale Kopie einer Lake-Datei, je Version einmal geholt.

    Für die Actions-Zusammenfassungen: dieselbe Datei, nur von der Platte —
    die Abfrage darauf liefert deshalb dasselbe Ergebnis. Scheitert irgendetwas,
    bleibt es beim entfernten Pfad.
    """
    if not remote.startswith("s3://"):
        return remote
    try:
        version = datei_version(remote)
        if version == "-":
            return remote
        name = _sicher(remote.removeprefix("s3://"))
        lokal = (
            cache_dir() / "_spiegel" / f"{name}.{hashlib.sha256(version.encode()).hexdigest()[:12]}"
        )
        if not lokal.exists():
            for alt in lokal.parent.glob(f"{name}.*"):
                alt.unlink(missing_ok=True)
            _holen(remote, lokal)
        os.utime(lokal)
        return str(lokal)
    except Exception as exc:  # noqa: BLE001 - die Kopie ist eine Abkürzung, keine Pflicht
        log.warning("Spiegel von %s nicht angelegt (%s) — lese entfernt.", remote, exc)
        return remote


# ---------------------------------------------------------------------------
# Finden
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Buendel:
    pfad: Path
    instrumente: frozenset[str]
    fingerprint: str
    zeilen: int


def _remote_dir(universe: str) -> str:
    return f"{PREFIX}/{_sicher(universe)}"


def _lokal_dir(universe: str) -> Path:
    return cache_dir() / _sicher(universe)


def _passt(manifest: dict, stand: str, gebraucht: set[str]) -> bool:
    return (
        manifest.get("format") == FORMAT
        and manifest.get("lake_stand") == stand
        and gebraucht <= set(manifest.get("instrumente", []))
    )


def _pruefen(pfad: Path, manifest: dict) -> bool:
    import pyarrow.parquet as pq

    if not pfad.exists() or pfad.stat().st_size != int(manifest.get("bytes", -1)):
        return False
    try:
        return pq.read_metadata(pfad).num_rows == int(manifest.get("zeilen", -1))
    except Exception:  # noqa: BLE001 - kaputt ist kaputt
        return False


def _als_buendel(pfad: Path, manifest: dict) -> Buendel:
    os.utime(pfad)  # zuletzt benutzt — für das Aufräumen
    return Buendel(
        pfad=pfad,
        instrumente=frozenset(manifest["instrumente"]),
        fingerprint=str(manifest["fingerprint"]),
        zeilen=int(manifest["zeilen"]),
    )


def finden(universe: str, gebraucht: Iterable[str], *, stand: str | None = None) -> Buendel | None:
    """Ein passendes Bündel, lokal oder aus dem Lake geholt — sonst ``None``.

    ``gebraucht`` sind die **materialisierten** Instrumente des Laufs.
    """
    gebraucht = set(gebraucht)
    stand = stand or lake_stand()

    lokal = _lokal_dir(universe)
    for js in sorted(lokal.glob(f"{stand}-*.json")) if lokal.is_dir() else []:
        try:
            manifest = json.loads(js.read_text())
        except (OSError, ValueError):
            continue
        pq_pfad = js.with_suffix(".parquet")
        if _passt(manifest, stand, gebraucht) and _pruefen(pq_pfad, manifest):
            log.info("%s: Bündel %s von der Platte.", universe, manifest["fingerprint"])
            return _als_buendel(pq_pfad, manifest)

    namen = [
        n
        for n in storage.list_children(_remote_dir(universe))
        if n.startswith(f"{stand}-") and n.endswith(".json")
    ]
    for name in sorted(namen):
        remote_js = storage.cache_path(f"{_remote_dir(universe)}/{name}")
        try:
            manifest = json.loads(storage._read_text(remote_js))
        except Exception as exc:  # noqa: BLE001
            log.warning("Bündel-Manifest %s nicht lesbar: %s", name, exc)
            continue
        if not _passt(manifest, stand, gebraucht):
            continue
        fp = str(manifest["fingerprint"])
        pq_pfad = lokal / f"{fp}.parquet"
        t0 = time.perf_counter()
        _holen(remote_js.removesuffix(".json") + ".parquet", pq_pfad)
        if not _pruefen(pq_pfad, manifest):
            log.warning("Bündel %s unvollständig geholt — verworfen.", fp)
            pq_pfad.unlink(missing_ok=True)
            continue
        (lokal / f"{fp}.json").write_text(json.dumps(manifest))
        log.info(
            "%s: Bündel %s geholt (%.0f MB, %.1f s).",
            universe,
            fp,
            pq_pfad.stat().st_size / 1e6,
            time.perf_counter() - t0,
        )
        aufraeumen(behalten=pq_pfad)
        return _als_buendel(pq_pfad, manifest)
    return None


def aufraeumen(*, behalten: Path | None = None) -> None:
    """Platte begrenzen: verwaiste Bauten weg, dann das am längsten Unbenutzte."""
    wurzel = cache_dir()
    if not wurzel.is_dir():
        return
    jetzt = time.time()
    for bau in wurzel.glob("*/.bau-*"):
        if jetzt - bau.stat().st_mtime > 6 * 3600:
            shutil.rmtree(bau, ignore_errors=True)
    dateien = [p for p in wurzel.rglob("*") if p.is_file() and ".bau-" not in str(p)]
    dateien = [p for p in dateien if not p.name.endswith(".json")]
    gesamt = sum(p.stat().st_size for p in dateien)
    grenze = cache_limit_bytes()
    for p in sorted(dateien, key=lambda p: p.stat().st_mtime):
        if gesamt <= grenze:
            break
        if behalten is not None and p == behalten:
            continue
        gesamt -= p.stat().st_size
        p.unlink(missing_ok=True)
        p.with_suffix(".json").unlink(missing_ok=True)
        log.info("Bündel-Cache: %s entfernt (Grenze %d MB).", p.name, grenze // 2**20)


# ---------------------------------------------------------------------------
# Bauen
# ---------------------------------------------------------------------------
@dataclass
class Mitschnitt:
    """Schreibt die Rohzeilen jedes gelesenen Blocks auf die Platte.

    Beim klassischen Laden schreibt `bulk_read.read_instruments` jeden Block
    zuerst **vollständig** (ganzes Lake-Fenster) in eine lokale Datei und
    stellt dieselbe Abfrage dann auf diese Datei. Am Ende werden die Blöcke zu
    einem Bündel zusammengesetzt und abgelegt. Jeder Fehler hier schaltet nur
    den Mitschnitt ab — der Lauf liest dann wie vorher.
    """

    universe: str
    stand: str
    verzeichnis: Path = field(init=False)
    #: Je Instrumentliste ein Block. Ein Schlüssel statt einer Liste: wird ein
    #: Block nach einem Netzfehler wiederholt, ersetzt er sich selbst, statt
    #: seine Zeilen ein zweites Mal ins Bündel zu legen.
    bloecke: dict[tuple[str, ...], Path] = field(default_factory=dict)
    kaputt: bool = False

    def __post_init__(self) -> None:
        self.verzeichnis = _lokal_dir(self.universe) / f".bau-{uuid.uuid4().hex[:10]}"
        self.verzeichnis.mkdir(parents=True, exist_ok=True)

    def aufnehmen(self, con, pfade: Sequence[str], instrumente: Sequence[str]) -> str | None:
        """Block auf die Platte — liefert den lokalen Pfad, oder ``None``."""
        if self.kaputt:
            return None
        schluessel = tuple(instrumente)
        alt = self.bloecke.pop(schluessel, None)
        if alt is not None:
            alt.unlink(missing_ok=True)
        ziel = self.verzeichnis / f"block_{len(self.bloecke):05d}_{uuid.uuid4().hex[:6]}.parquet"
        try:
            # `COPY` nimmt keine Parameter — Quellen und Ziel als Literale.
            quellen = ", ".join(storage._sql_literal(p) for p in pfade)
            con.execute(
                f"COPY (SELECT * FROM read_parquet([{quellen}], union_by_name=true) "
                f"ORDER BY instrument, date) TO {storage._sql_literal(str(ziel))} "
                "(FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        except Exception as exc:  # noqa: BLE001 - nie den Lauf kosten
            log.warning(
                "%s: Bündel-Mitschnitt abgebrochen (%s) — lese wie bisher.", self.universe, exc
            )
            self.verwerfen()
            return None
        self.bloecke[schluessel] = ziel
        return str(ziel)

    def verwerfen(self) -> None:
        self.kaputt = True
        shutil.rmtree(self.verzeichnis, ignore_errors=True)

    def abschliessen(self, *, ablegen: bool = True) -> Buendel | None:
        """Blöcke zusammensetzen, lokal behalten und im Lake ablegen. Wirft nie."""
        if self.kaputt or not self.bloecke:
            self.verwerfen()
            return None
        try:
            return self._abschliessen(ablegen)
        except Exception as exc:  # noqa: BLE001 - nie den Lauf kosten
            log.warning("%s: Bündel nicht gebaut (%s).", self.universe, exc)
            return None
        finally:
            self.verwerfen()

    def _abschliessen(self, ablegen: bool) -> Buendel | None:
        import pyarrow.parquet as pq

        if lake_stand() != self.stand:
            log.warning("%s: Lake hat sich beim Laden geändert — kein Bündel.", self.universe)
            return None
        instrumente = sorted({i for teil in self.bloecke for i in teil})
        fp = fingerprint(self.stand, instrumente)
        lokal = _lokal_dir(self.universe)
        roh = self.verzeichnis / "buendel.parquet"
        bloecke = sorted(self.bloecke.items())  # nach Instrument — das Bündel ist sortiert
        schema = pq.read_schema(bloecke[0][1])
        zeilen = 0
        with pq.ParquetWriter(roh, schema, compression="zstd") as schreiber:
            for _teil, pfad in bloecke:
                pf = pq.ParquetFile(pfad)
                if not pf.schema_arrow.equals(schema):
                    # Gemischte Schemata hiessen: ein Block-Read über
                    # `union_by_name` sähe andere Spalten als ein Read übers
                    # Bündel. Dann lieber keins.
                    log.warning("%s: Schemata der Blöcke weichen ab — kein Bündel.", self.universe)
                    return None
                for i in range(pf.num_row_groups):
                    tab = pf.read_row_group(i)
                    zeilen += tab.num_rows
                    schreiber.write_table(tab, row_group_size=ROW_GROUP)
                pfad.unlink(missing_ok=True)
        ziel = lokal / f"{fp}.parquet"
        roh.replace(ziel)
        manifest = {
            "format": FORMAT,
            "fingerprint": fp,
            "universe": self.universe,
            "lake_stand": self.stand,
            "zeitrahmen": "1d",
            "quelle": "us_equities_resolved",
            "instrumente": instrumente,
            "zeilen": zeilen,
            "bytes": ziel.stat().st_size,
            "spalten": [[f.name, str(f.type)] for f in schema],
            "gebaut": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        text = json.dumps(manifest)
        (lokal / f"{fp}.json").write_text(text)
        log.info(
            "%s: Bündel %s gebaut — %d Papiere, %d Zeilen, %.0f MB.",
            self.universe,
            fp,
            len(instrumente),
            zeilen,
            manifest["bytes"] / 1e6,
        )
        if ablegen:
            try:
                basis = storage.cache_path(f"{_remote_dir(self.universe)}/{fp}")
                # Erst die Daten, dann das Manifest: ein Manifest ist die
                # Zusage, dass die Datei daneben vollständig liegt.
                _ablegen(ziel, basis + ".parquet")
                storage._write_text(basis + ".json", text)
                log.info("%s: Bündel abgelegt unter %s.parquet", self.universe, basis)
            except Exception as exc:  # noqa: BLE001
                log.warning("%s: Bündel nicht abgelegt (%s) — bleibt lokal.", self.universe, exc)
        aufraeumen(behalten=ziel)
        return _als_buendel(ziel, manifest)


def bauen(
    universe: str,
    instrumente: Sequence[str],
    *,
    block: int = 100,
    ablegen: bool = True,
    erzwingen: bool = False,
) -> tuple[Buendel | None, bool]:
    """Bündel für eine Instrumentliste bauen — ``(bündel, neu_gebaut)``.

    Idempotent: liegt schon ein passendes (lokal oder im Lake), wird es
    zurückgegeben, ohne zu bauen. Liest nur Rohzeilen, keine Adjustierung.
    """
    from quantrace import bulk_read

    vorhandene = bulk_read.materialised_keys()
    vorhanden = sorted(i for i in set(instrumente) if i in vorhandene)
    if not vorhanden:
        return None, False
    stand = lake_stand()
    if not erzwingen:
        da = finden(universe, vorhanden, stand=stand)
        if da is not None:
            return da, False
    mit = Mitschnitt(universe, stand)
    con = storage._duckdb_conn()
    try:
        for von in range(0, len(vorhanden), block):
            teil = vorhanden[von : von + block]
            pfade = storage.parquet_files(
                [f"{bulk_read.RESOLVED_PREFIX}/instrument={i}" for i in teil]
            )
            if mit.aufnehmen(con, pfade, teil) is None:
                raise RuntimeError("Block konnte nicht geschrieben werden — siehe Log.")
            log.info("%s: %d/%d Papiere gelesen.", universe, von + len(teil), len(vorhanden))
    except BaseException:
        mit.verwerfen()
        raise
    finally:
        con.close()
    return mit.abschliessen(ablegen=ablegen), True


# ---------------------------------------------------------------------------
# Zweite Stufe: das fertige Ergebnis
# ---------------------------------------------------------------------------
#: Erhöhen, wenn sich die Verarbeitung ändert, ohne dass sich eine der Dateien
#: in `_VERARBEITUNG_QUELLEN` ändert — etwa durch eine neue Bibliotheksversion
#: mit anderem Rundungsverhalten. Code-Änderungen in den gelisteten Dateien
#: machen alte Ergebnisse von selbst ungültig.
VERARBEITUNG = 1
_VERARBEITUNG_QUELLEN = (
    "adjust.py",
    "befunde.py",
    "buendel.py",
    "bulk_read.py",
    "calendars.py",
    "data_agent.py",
    "einheiten.py",
    "invarianten.py",
    "kursspruenge.py",
    "membership.py",
    "models.py",
    "quality.py",
    "resolve.py",
)
#: Zeilen je Schreibschritt, so gewählt, dass ein Schritt ~64 MB kopiert.
_SCHREIB_BYTES = 64 * 2**20


def verarbeitungs_stand() -> str:
    """Code, Bibliotheken und Korrektur-Register — alles, was aus denselben
    Rohzeilen ein anderes Ergebnis machen kann."""
    from importlib import metadata

    from quantrace import befunde

    h = hashlib.sha256(f"v{VERARBEITUNG}".encode())
    paket = Path(__file__).resolve().parent
    for name in _VERARBEITUNG_QUELLEN:
        datei = paket / name
        h.update(name.encode())
        h.update(datei.read_bytes() if datei.exists() else b"-")
    for lib in ("pandas", "numpy", "pyarrow", "duckdb", "exchange_calendars"):
        try:
            h.update(f"{lib}={metadata.version(lib)}".encode())
        except metadata.PackageNotFoundError:
            h.update(f"{lib}=-".encode())
    ordner = befunde.DEFAULT_CORRECTIONS_DIR
    for datei in sorted(ordner.rglob("*.yaml")) if ordner.exists() else []:
        h.update(str(datei.relative_to(ordner)).encode())
        h.update(datei.read_bytes())
    return h.hexdigest()[:12]


def ergebnis_schluessel(
    *,
    stand: str,
    zuordnung: dict[str, str],
    fehlend: Sequence[str],
    start,
    end,
    adjusted: bool,
    calendar: str | None,
    actions: dict[str, object],
) -> str:
    """Schlüssel des fertigen Ergebnisses — **je Fenster**.

    Ein Ergebnis über das volle Fenster lässt sich nicht auf ein kürzeres
    zuschneiden: die Rückwärts-Adjustierung rechnet ab dem Fensterende (eine
    Dividende nach dem Ende verschiebt jeden früheren Kurs), und Bereinigung,
    Qualitätsprüfung und Erlös-Annahmen schauen aufs Fenster. Geprüft in
    ``tests/test_buendel.py::test_zuschneiden_waere_falsch``.
    """
    teile = {
        "format": FORMAT,
        "verarbeitung": verarbeitungs_stand(),
        "stand": stand,
        "zuordnung": sorted(zuordnung.items()),
        "fehlend": sorted(fehlend),
        "fenster": [str(start), str(end)],
        "adjusted": bool(adjusted),
        "calendar": calendar,
        "actions": actions,
        "umgebung": {
            k: os.environ.get(k, "")
            for k in ("QUANTRACE_MAX_ADJUST_WINDOW_DAYS", "QUANTRACE_LAKE_START")
        },
    }
    roh = json.dumps(teile, sort_keys=True, default=str).encode()
    return hashlib.sha256(roh).hexdigest()[:20]


@dataclass
class Ergebnis:
    """Das fertige `MarketData` eines Loads, abgelegt unter seinem Schlüssel.

    ``bundles/<universum>/verarbeitet/<schluessel>.parquet`` (der breite
    Kursrahmen) und ``.json`` (alle übrigen Felder). Lokal wie im Lake; jeder
    Fehler heisst nur: neu rechnen.
    """

    universe: str
    schluessel: str

    def _lokal(self) -> Path:
        return _lokal_dir(self.universe) / "verarbeitet" / self.schluessel

    def _remote(self) -> str:
        return storage.cache_path(f"{_remote_dir(self.universe)}/verarbeitet/{self.schluessel}")

    def laden(self):
        """Das Ergebnis — oder ``None``. Wirft nie."""
        try:
            return self._laden()
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: fertiges Ergebnis nicht lesbar (%s) — rechne neu.", self.universe, exc)
            return None

    def _laden(self):
        lokal = self._lokal()
        pq_pfad, js_pfad = lokal.with_suffix(".parquet"), lokal.with_suffix(".json")
        if not js_pfad.exists():
            remote_js = self._remote() + ".json"
            if not storage.exists(remote_js):
                return None
            meta = json.loads(storage._read_text(remote_js))
            t0 = time.perf_counter()
            _holen(self._remote() + ".parquet", pq_pfad)
            js_pfad.write_text(json.dumps(meta))
            log.info(
                "%s: fertiges Ergebnis geholt (%.1f s).", self.universe, time.perf_counter() - t0
            )
            aufraeumen(behalten=pq_pfad)
        meta = json.loads(js_pfad.read_text())
        if not pq_pfad.exists() or pq_pfad.stat().st_size != int(meta.get("bytes", -1)):
            return None
        md = _aus_teilen(meta, pq_pfad)
        if md.content_hash != meta.get("content_hash"):
            log.warning("%s: fertiges Ergebnis weicht ab — verworfen.", self.universe)
            pq_pfad.unlink(missing_ok=True)
            js_pfad.unlink(missing_ok=True)
            return None
        os.utime(pq_pfad)
        return md

    def ablegen(self, md, *, hochladen: bool = True) -> None:
        """Lokal schreiben und im Lake ablegen. Wirft nie."""
        try:
            self._ablegen_lokal(md)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: fertiges Ergebnis nicht geschrieben (%s).", self.universe, exc)
            return
        if hochladen:
            try:
                _ablegen(self._lokal().with_suffix(".parquet"), self._remote() + ".parquet")
                storage._write_text(
                    self._remote() + ".json", self._lokal().with_suffix(".json").read_text()
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("%s: fertiges Ergebnis nicht abgelegt (%s).", self.universe, exc)
        aufraeumen(behalten=self._lokal().with_suffix(".parquet"))

    def _ablegen_lokal(self, md) -> None:
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        lokal = self._lokal()
        lokal.parent.mkdir(parents=True, exist_ok=True)
        pq_pfad = lokal.with_suffix(".parquet")
        zwischen = pq_pfad.with_name(pq_pfad.name + f".{uuid.uuid4().hex[:8]}.part")
        frame = md.frame
        dicht = len(frame.columns) > 0 and all(dt == np.float64 for dt in frame.dtypes)
        # In Zeilenscheiben: jede Scheibe wird kopiert, und der ganze Rahmen
        # auf einmal hiesse eine zweite Kopie neben dem fertigen Ergebnis.
        schritt = max(1, _SCHREIB_BYTES // max(1, frame.shape[1] * 8))
        namen = ["date"] + [f"c{i}" for i in range(frame.shape[1])]
        try:
            schreiber = None
            for von in range(0, max(1, len(frame)), schritt):
                scheibe = frame.iloc[von : von + schritt]
                if dicht:
                    block = scheibe.to_numpy()
                    tab = pa.Table.from_arrays(
                        [pa.array(scheibe.index.to_numpy())]
                        + [pa.array(block[:, i]) for i in range(block.shape[1])],
                        names=namen,
                    )
                else:
                    tab = pa.Table.from_pandas(scheibe, preserve_index=True)
                if schreiber is None:
                    schreiber = pq.ParquetWriter(zwischen, tab.schema, compression="zstd")
                schreiber.write_table(tab)
            if schreiber is not None:
                schreiber.close()
            zwischen.replace(pq_pfad)
        finally:
            zwischen.unlink(missing_ok=True)
        meta = md.model_dump(mode="json")
        meta["schluessel"] = self.schluessel
        meta["bytes"] = pq_pfad.stat().st_size
        meta["rahmen"] = (
            {
                "art": "dicht",
                "spalten": [list(c) for c in frame.columns],
                "spalten_namen": list(frame.columns.names),
                "index_name": frame.index.name,
            }
            if dicht
            else {"art": "pandas"}
        )
        lokal.with_suffix(".json").write_text(json.dumps(meta))


def _dicht_lesen(pq_pfad: Path, rahmen: dict):
    """Den breiten float64-Rahmen direkt in **ein** vorab angelegtes Array lesen.

    `pd.read_parquet` hielte die Arrow-Tabelle und den pandas-Block
    gleichzeitig — doppelter Rahmen in der Spitze. So ist es der Rahmen plus
    eine Row-Group.
    """
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(pq_pfad)
    spalten = rahmen["spalten"]
    werte = np.empty((pf.metadata.num_rows, len(spalten)), dtype=np.float64, order="F")
    tage = []
    zeile = 0
    for g in range(pf.num_row_groups):
        tab = pf.read_row_group(g)
        n = tab.num_rows
        tage.append(tab.column(0).to_numpy())
        for i in range(len(spalten)):
            werte[zeile : zeile + n, i] = tab.column(i + 1).to_numpy()
        zeile += n
        del tab
    index = pd.DatetimeIndex(np.concatenate(tage) if tage else [], name=rahmen["index_name"])
    spalten_index = pd.MultiIndex.from_tuples(
        [tuple(c) for c in spalten], names=rahmen["spalten_namen"]
    )
    return pd.DataFrame(werte, index=index, columns=spalten_index, copy=False)


def _aus_teilen(meta: dict, pq_pfad: Path):
    import pyarrow.parquet as pq

    from quantrace.models import MarketData

    weg = {"schluessel", "bytes", "content_hash", "rahmen"}
    felder = {k: v for k, v in meta.items() if k not in weg}
    rahmen = meta.get("rahmen") or {"art": "pandas"}
    if rahmen["art"] == "dicht":
        frame = _dicht_lesen(pq_pfad, rahmen)
    else:
        tabelle = pq.read_table(pq_pfad)
        frame = tabelle.to_pandas(self_destruct=True)
        del tabelle
    return MarketData(**felder, frame=frame)


__all__ = [
    "Buendel",
    "Ergebnis",
    "ergebnis_schluessel",
    "verarbeitungs_stand",
    "Mitschnitt",
    "aufraeumen",
    "bauen",
    "cache_dir",
    "finden",
    "fingerprint",
    "lake_stand",
    "modus",
    "schreibe_stempel",
    "spiegeln",
]

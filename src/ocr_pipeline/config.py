"""Pipeline configuration models."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ocr_pipeline.book import Rules, default_rules


def _resolve_path(v: Path) -> Path:
    return v.expanduser().resolve()


ResolvedPath = Annotated[Path, AfterValidator(_resolve_path)]
OutFormat = Literal["md"]
# book pages on one scanned PDF page: 1 (a single page) or 2 (a spread,
# cut into exact left/right halves)
PagesPerScan = Literal[1, 2]


class BaseConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # the book's noise rules: the packaged default, a book file on top
    # (--book) and --extra-heads added (see book.load_book)
    rules: Rules = Field(default_factory=default_rules)
    remove_blank_lines: bool = True


class PipelineConfig(BaseConfig):
    pdf: ResolvedPath
    out_format: OutFormat = "md"
    out_file: ResolvedPath
    temp_work_dir: ResolvedPath
    total_pages: int | None = None
    start: int = Field(default=1, ge=1)
    end: int | None = None
    lang: str = "eng"
    title: str | None = Field(default=None, validate_default=True)
    author: str | None = None
    source: str | None = None
    dpi: int = Field(default=300, ge=1)
    psm: int = Field(default=6, ge=0, le=13)
    pages_per_scan: PagesPerScan = 1
    workers: int = Field(default=4, ge=1)
    no_header: bool = False

    @field_validator("title", mode="after")
    @classmethod
    def build_title(cls, title: str | None, info: ValidationInfo) -> str | None:
        if title is None and "pdf" in info.data:
            pdf: Path = info.data["pdf"]
            return pdf.stem
        return title

    @field_validator("out_file", mode="after")
    @classmethod
    def out_file_path(cls, v: Path, info: ValidationInfo) -> Path:
        """Out file path logic
        - Always keep original extension supplied in out_file argument
        - If out_format does not match out_file extension, append out_format extension
        - If out_format do match out_file extension, do nothing
        """
        if (
            "out_format" in info.data
            and v.suffix.lower() != f".{info.data['out_format']}"
        ):
            return v.with_name(v.name + f".{info.data['out_format']}")
        return v

    @model_validator(mode="after")
    def validate_start(self) -> Self:
        if self.end is not None and self.start > self.end:
            raise ValueError(f"start ({self.start}) must be <= end ({self.end})")
        return self

    @field_validator("pdf", mode="after")
    @classmethod
    def validate_pdf(cls, v: Path) -> Path:
        if not v.is_file() or v.stat().st_size == 0:
            raise ValueError(f"PDF ({str(v)}) does not exist or is empty")
        return v


class FilterOnlyConfig(BaseConfig):
    file: ResolvedPath
    dry_run: bool = False


def _existing_lines_json(v: Path | None) -> Path | None:
    if v is not None and not v.is_file():
        raise ValueError(f"rules run's lines file ({v}) does not exist")
    return v


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    note: ResolvedPath
    gold_dir: ResolvedPath
    # a rules run's .lines.json: its removals on gold spreads count as noise
    full_noise_from: ResolvedPath | None = None

    @field_validator("note", mode="after")
    @classmethod
    def validate_note(cls, v: Path) -> Path:
        if not v.is_file():
            raise ValueError(f"note ({v}) does not exist")
        return v

    @field_validator("gold_dir", mode="after")
    @classmethod
    def validate_gold_dir(cls, v: Path) -> Path:
        if not v.is_dir():
            raise ValueError(f"gold directory ({v}) does not exist")
        return v

    @field_validator("full_noise_from", mode="after")
    @classmethod
    def validate_full_noise_from(cls, v: Path | None) -> Path | None:
        return _existing_lines_json(v)


class LlmEvalConfig(BaseModel):
    """`ocr-pipeline llm-eval`: judge a note's removed lines with a model, or
    with `kept`, its suspicious kept lines (M3-1). Unset concurrency and
    timeout come from the provider's defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    note: ResolvedPath
    provider: Literal["gemini", "deepseek", "local"]
    model: str | None = None
    concurrency: int | None = Field(default=None, ge=1)
    timeout_s: float | None = Field(default=None, gt=0)
    batch_size: int = Field(default=20, ge=1)
    decoys_per_batch: int = Field(default=3, ge=0)
    seed: int = 0
    limit: int | None = Field(default=None, ge=1)
    kept: bool = False
    full_noise_from: ResolvedPath | None = None  # as in EvalConfig; with kept
    # None: no gold (neither --gold-dir nor a book's gold_dir): no gold metrics
    gold_dir: ResolvedPath | None = None
    out_dir: ResolvedPath = Path("data/work/llm_runs")

    @field_validator("note", mode="after")
    @classmethod
    def validate_note(cls, v: Path) -> Path:
        if not v.is_file():
            raise ValueError(f"note ({v}) does not exist")
        return v

    @field_validator("full_noise_from", mode="after")
    @classmethod
    def validate_full_noise_from(cls, v: Path | None) -> Path | None:
        return _existing_lines_json(v)

    @model_validator(mode="after")
    def full_noise_needs_kept(self) -> Self:
        if self.full_noise_from is not None and not self.kept:
            raise ValueError("--full-noise-from scores kept-line runs: add --kept")
        return self


class AuditConfig(BaseModel):
    """`ocr-pipeline audit` (M3-2): start a run on `note` with a provider or a
    saved report (`from_run`), or continue run `resume`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    note: ResolvedPath | None = None
    provider: Literal["gemini", "deepseek", "local"] | None = None
    model: str | None = None
    concurrency: int | None = Field(default=None, ge=1)
    timeout_s: float | None = Field(default=None, gt=0)
    batch_size: int = Field(default=20, ge=1)
    decoys_per_batch: int = Field(default=3, ge=0)
    seed: int = 0
    limit: int | None = Field(default=None, ge=1)
    gold_dir: ResolvedPath | None = None  # None: no gold, no gold metrics
    out_dir: ResolvedPath = Path("data/work/llm_runs")
    from_run: ResolvedPath | None = None
    resume: str | None = None
    checkpoints: ResolvedPath = Path("data/work/audit.sqlite")

    @model_validator(mode="after")
    def one_way_to_start(self) -> Self:
        if self.resume is not None:
            if self.note is not None or self.from_run is not None:
                raise ValueError("--resume takes no note and no --from-run")
            return self
        if self.note is None:
            raise ValueError("give a note, or --resume <run id>")
        if not self.note.is_file():
            raise ValueError(f"note ({self.note}) does not exist")
        if (self.provider is None) == (self.from_run is None):
            raise ValueError("give either --provider or --from-run")
        if self.from_run is not None and not self.from_run.is_file():
            raise ValueError(f"report ({self.from_run}) does not exist")
        return self

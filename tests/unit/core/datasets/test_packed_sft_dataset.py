from unittest.mock import Mock

import pytest
import torch

from oumi.core.datasets.base_sft_dataset import BaseSftDataset
from oumi.core.datasets.packed_sft_dataset import PackedSftDataset
from oumi.core.types.conversation import Conversation, Message, Role


class MockBaseSftDataset(BaseSftDataset):
    """Mock dataset for testing PackedSftDataset."""

    dataset_name = "mock"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._data = self._load_data()  # type: ignore

    def _load_data(self):
        return [
            {
                "input_ids": [1, 2, 3],
                "labels": [1, 2, 3],
            },
            {
                "input_ids": [4, 5],
                "labels": [4, 5],
            },
            {
                "input_ids": [6, 7, 8, 9],
                "labels": [6, 7, 8, 9],
            },
        ]

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def transform_conversation(self, example):
        return Conversation(messages=[Message(role=Role.USER, content="test")])


@pytest.fixture
def mock_base_dataset():
    return MockBaseSftDataset(
        dataset_name="mock",
        tokenizer=Mock(),
    )


def test_packed_sft_dataset_initialization(mock_base_dataset):
    """Test basic initialization of PackedSftDataset."""
    with pytest.raises(ValueError, match="pad_token_id"):
        PackedSftDataset(
            base_dataset=mock_base_dataset,
            max_seq_len=5,
            enable_padding=True,
        )

    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=5,
        enable_padding=True,
        pad_token_id=0,
    )
    assert isinstance(dataset, PackedSftDataset)
    assert dataset._max_seq_len == 5
    assert dataset._pad_token_id == 0


def test_packed_sft_dataset_split_no_padding_no_concat(mock_base_dataset):
    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=5,
        enable_padding=False,
        concat_token_id=None,
        show_progress=False,
        split_samples=True,
        pad_token_id=None,
    )

    assert len(dataset) == 2  # 9 tokens // max_seq_len = 5 == 2 packs

    first_pack = dataset[0]
    assert isinstance(first_pack["input_ids"], torch.Tensor)
    assert first_pack["input_ids"].tolist() == [1, 2, 3, 4, 5]
    assert first_pack["labels"].tolist() == [1, 2, 3, 4, 5]

    second_pack = dataset[1]
    assert isinstance(second_pack["input_ids"], torch.Tensor)
    assert second_pack["input_ids"].tolist() == [6, 7, 8, 9]
    assert second_pack["labels"].tolist() == [6, 7, 8, 9]


def test_packed_sft_dataset_split_with_padding_no_concat(mock_base_dataset):
    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=5,
        enable_padding=True,
        concat_token_id=None,
        show_progress=False,
        split_samples=True,
        pad_token_id=142,
    )

    assert len(dataset) == 2  # 9 tokens // max_seq_len = 5 == 2 packs

    first_pack = dataset[0]
    assert isinstance(first_pack["input_ids"], torch.Tensor)
    assert first_pack["input_ids"].tolist() == [1, 2, 3, 4, 5]
    assert first_pack["labels"].tolist() == [1, 2, 3, 4, 5]

    second_pack = dataset[1]
    assert isinstance(second_pack["input_ids"], torch.Tensor)
    assert second_pack["input_ids"].tolist() == [6, 7, 8, 9, 142]
    assert second_pack["labels"].tolist() == [6, 7, 8, 9, -100]


def test_packed_sft_dataset_no_split_with_padding_no_concat(mock_base_dataset):
    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=4,
        enable_padding=True,
        concat_token_id=None,
        show_progress=False,
        split_samples=False,
        pad_token_id=142,
    )

    assert len(dataset) == 3  # 3 samples, 9 tokens, but can't be split

    first_pack = dataset[0]
    assert isinstance(first_pack["input_ids"], torch.Tensor)
    assert first_pack["input_ids"].tolist() == [1, 2, 3, 142]
    assert first_pack["labels"].tolist() == [1, 2, 3, -100]

    second_pack = dataset[1]
    assert isinstance(second_pack["input_ids"], torch.Tensor)
    assert second_pack["input_ids"].tolist() == [4, 5, 142, 142]
    assert second_pack["labels"].tolist() == [4, 5, -100, -100]

    third_pack = dataset[2]
    assert isinstance(third_pack["input_ids"], torch.Tensor)
    assert third_pack["input_ids"].tolist() == [6, 7, 8, 9]
    assert third_pack["labels"].tolist() == [6, 7, 8, 9]


def test_packed_sft_dataset_no_split_no_padding_no_concat(mock_base_dataset):
    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=4,
        enable_padding=False,
        concat_token_id=None,
        show_progress=False,
        split_samples=False,
        pad_token_id=142,
    )

    assert len(dataset) == 3  # 3 samples, 9 tokens, but can't be split

    first_pack = dataset[0]
    assert isinstance(first_pack["input_ids"], torch.Tensor)
    assert first_pack["input_ids"].tolist() == [1, 2, 3]
    assert first_pack["labels"].tolist() == [1, 2, 3]

    second_pack = dataset[1]
    assert isinstance(second_pack["input_ids"], torch.Tensor)
    assert second_pack["input_ids"].tolist() == [4, 5]
    assert second_pack["labels"].tolist() == [4, 5]

    third_pack = dataset[2]
    assert isinstance(third_pack["input_ids"], torch.Tensor)
    assert third_pack["input_ids"].tolist() == [6, 7, 8, 9]
    assert third_pack["labels"].tolist() == [6, 7, 8, 9]


def test_packed_sft_dataset_split_no_padding_with_concat(
    mock_base_dataset,
):
    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=6,
        enable_padding=False,
        concat_token_id=42,
        show_progress=False,
        split_samples=True,
        pad_token_id=None,
    )

    assert len(dataset) == 2

    first_pack = dataset[0]
    assert isinstance(first_pack["input_ids"], torch.Tensor)
    assert first_pack["input_ids"].tolist() == [1, 2, 3, 42, 4, 5]
    assert first_pack["labels"].tolist() == [1, 2, 3, -100, 4, 5]

    second_pack = dataset[1]
    assert isinstance(second_pack["input_ids"], torch.Tensor)
    assert second_pack["input_ids"].tolist() == [6, 7, 8, 9]
    assert second_pack["labels"].tolist() == [6, 7, 8, 9]


def test_packed_sft_dataset_split_with_with_padding_with_concat(
    mock_base_dataset,
):
    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=6,
        enable_padding=True,
        concat_token_id=42,
        show_progress=False,
        split_samples=True,
        pad_token_id=142,
    )

    assert len(dataset) == 2

    first_pack = dataset[0]
    assert isinstance(first_pack["input_ids"], torch.Tensor)
    assert first_pack["input_ids"].tolist() == [1, 2, 3, 42, 4, 5]
    assert first_pack["labels"].tolist() == [1, 2, 3, -100, 4, 5]

    second_pack = dataset[1]
    assert isinstance(second_pack["input_ids"], torch.Tensor)
    assert second_pack["input_ids"].tolist() == [6, 7, 8, 9, 142, 142]
    assert second_pack["labels"].tolist() == [6, 7, 8, 9, -100, -100]


@pytest.mark.parametrize("split_samples", [True, False])
def test_packed_dataset_with_long_sample(mock_base_dataset, split_samples):
    """Test handling of samples longer than max_seq_len."""
    long_sample = {
        "input_ids": [10] * 10,
        "labels": [10] * 10,
    }
    mock_base_dataset._data.append(long_sample)

    dataset = PackedSftDataset(
        base_dataset=mock_base_dataset,
        max_seq_len=5,
        split_samples=split_samples,
        enable_padding=False,
        show_progress=False,
    )

    if split_samples:
        # Should split long samples into multiple packs
        assert len(dataset) == 4  # 19 tokens // 5 = 4
    else:
        # Should skip long samples with warning
        assert (
            len(dataset) == 2
        )  # 0+1 packed, 2 added, 3 ignored ignored because too long == 2 packs


def test_packed_dataset_oob():
    """Test handling of out of bounds index."""
    base_dataset = MockBaseSftDataset(
        dataset_name="mock",
        tokenizer=Mock(),
    )
    base_dataset._data = [{"input_ids": [], "labels": []}]  # type: ignore

    dataset = PackedSftDataset(
        base_dataset=base_dataset,
        max_seq_len=5,
        enable_padding=False,
        show_progress=False,
    )

    assert len(dataset) == 0
    with pytest.raises(IndexError):
        _ = dataset[0]


def test_packed_dataset_empty_base_dataset():
    """Test handling of empty base dataset."""
    base_dataset = MockBaseSftDataset(
        dataset_name="mock",
        tokenizer=Mock(),
    )
    base_dataset._data = []  # type: ignore

    with pytest.raises(ValueError, match="Cannot pack empty dataset."):
        PackedSftDataset(
            base_dataset=base_dataset,
            max_seq_len=5,
            enable_padding=False,
            show_progress=False,
        )


@pytest.mark.parametrize(
    "invalid_data",
    [
        {"input_ids": [1, 2, 3]},  # Missing labels
        {"labels": [1, 2, 3]},  # Missing input_ids
    ],
)
def test_packed_dataset_validation(invalid_data):
    """Test validation of required keys in base dataset."""

    class InvalidMockDataset(MockBaseSftDataset):
        def _load_data(self):
            return [invalid_data]

    with pytest.raises(ValueError, match="must contain"):
        PackedSftDataset(
            base_dataset=InvalidMockDataset(
                dataset_name="mock",
                tokenizer=Mock(),
                task="sft",
                return_tensors=True,
            ),
            max_seq_len=5,
            enable_padding=False,
            show_progress=False,
        )


@pytest.mark.parametrize("max_seq_len", [0, -1, -10])
@pytest.mark.parametrize("split_samples", [False, True])
def test_packed_dataset_rejects_non_positive_max_seq_len(
    mock_base_dataset, max_seq_len, split_samples
):
    """Non-positive max_seq_len must raise ValueError instead of looping forever."""
    with pytest.raises(ValueError, match="max_seq_len"):
        PackedSftDataset(
            base_dataset=mock_base_dataset,
            max_seq_len=max_seq_len,
            enable_padding=False,
            split_samples=split_samples,
            show_progress=False,
        )


@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize(
    "bad_sample",
    [
        {"input_ids": [1, 2, 3], "labels": [1, 2]},
        {"input_ids": [], "labels": [1]},
    ],
)
def test_packed_dataset_rejects_mismatched_lengths(as_tensor, bad_sample):
    """Samples with mismatched input_ids and labels lengths raise ValueError."""

    class MismatchedDataset(MockBaseSftDataset):
        def _load_data(self):
            first = (
                {
                    "input_ids": torch.tensor([1, 2], dtype=torch.long),
                    "labels": torch.tensor([1, 2], dtype=torch.long),
                }
                if as_tensor
                else {"input_ids": [1, 2], "labels": [1, 2]}
            )
            second = (
                {
                    "input_ids": torch.tensor(
                        bad_sample["input_ids"], dtype=torch.long
                    ),
                    "labels": torch.tensor(bad_sample["labels"], dtype=torch.long),
                }
                if as_tensor
                else bad_sample
            )
            return [first, second]

    with pytest.raises(ValueError, match="mismatched 'input_ids'"):
        PackedSftDataset(
            base_dataset=MismatchedDataset(dataset_name="mock", tokenizer=Mock()),
            max_seq_len=6,
            enable_padding=True,
            pad_token_id=0,
            show_progress=False,
        )


@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize("split_samples", [False, True])
@pytest.mark.parametrize("enable_padding", [False, True])
@pytest.mark.parametrize("concat_token_id", [None, 99])
def test_packed_dataset_tensor_and_sequence_equivalence(
    as_tensor, split_samples, enable_padding, concat_token_id
):
    """Tensor and list inputs produce identical packs across all option combinations."""
    rng = torch.Generator().manual_seed(1234)
    raw_samples = [
        [],
        [1, 2, 3],
        [4, 5],
        [6, 7, 8, 9, 10, 11, 12],
        [13],
        [14, 15, 16, 17, 18],
        [19, 20],
        [21, 22, 23, 24, 25, 26],
        [],
        [27],
    ]
    samples = []
    for seq in raw_samples:
        labels_seq = [-100 if i % 2 == 0 else tok for i, tok in enumerate(seq)]
        if as_tensor:
            samples.append(
                {
                    "input_ids": torch.tensor(seq, dtype=torch.long),
                    "labels": torch.tensor(labels_seq, dtype=torch.long),
                }
            )
        else:
            samples.append({"input_ids": list(seq), "labels": list(labels_seq)})

    # Also verify a 2D / int32 tensor sample works cleanly when as_tensor=True
    if as_tensor:
        samples[1] = {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.int32),
            "labels": torch.tensor([[-100, 2, 3]], dtype=torch.int32),
        }
        del rng

    class CustomDataset(MockBaseSftDataset):
        def _load_data(self):
            return samples

    base_ds = CustomDataset(dataset_name="mock", tokenizer=Mock())
    packed = PackedSftDataset(
        base_dataset=base_ds,
        max_seq_len=5,
        enable_padding=enable_padding,
        pad_token_id=0 if enable_padding else None,
        split_samples=split_samples,
        concat_token_id=concat_token_id,
        show_progress=False,
    )

    # Simple reference packer matching the exact packing contract
    ref_packs: list[tuple[list[int], list[int]]] = []
    buf_ids: list[int] = []
    buf_lbls: list[int] = []
    max_len = 5

    def emit_ref(ids: list[int], lbls: list[int]) -> None:
        out_i = list(ids)
        out_l = list(lbls)
        if enable_padding and len(out_i) < max_len:
            pad_n = max_len - len(out_i)
            out_i.extend([0] * pad_n)
            out_l.extend([-100] * pad_n)
        ref_packs.append((out_i, out_l))

    for s in samples:
        seq = s["input_ids"].reshape(-1).tolist() if as_tensor else s["input_ids"]
        lbl = s["labels"].reshape(-1).tolist() if as_tensor else s["labels"]
        if len(seq) > max_len and not split_samples:
            continue
        if len(seq) == 0:
            continue
        if (
            not split_samples
            and buf_ids
            and len(buf_ids) + len(seq) + (1 if concat_token_id is not None else 0)
            > max_len
        ):
            emit_ref(buf_ids, buf_lbls)
            buf_ids, buf_lbls = [], []
        if buf_ids and concat_token_id is not None:
            buf_ids.append(concat_token_id)
            buf_lbls.append(-100)
        buf_ids.extend(seq)
        buf_lbls.extend(lbl)
        if split_samples:
            while len(buf_ids) >= max_len:
                emit_ref(buf_ids[:max_len], buf_lbls[:max_len])
                buf_ids = buf_ids[max_len:]
                buf_lbls = buf_lbls[max_len:]
        elif len(buf_ids) == max_len:
            emit_ref(buf_ids, buf_lbls)
            buf_ids, buf_lbls = [], []

    if buf_ids:
        if split_samples:
            while buf_ids:
                emit_ref(buf_ids[:max_len], buf_lbls[:max_len])
                buf_ids = buf_ids[max_len:]
                buf_lbls = buf_lbls[max_len:]
        else:
            emit_ref(buf_ids, buf_lbls)

    assert len(packed) == len(ref_packs)
    for idx, (exp_ids, exp_lbls) in enumerate(ref_packs):
        assert packed[idx]["input_ids"].dtype == torch.long
        assert packed[idx]["labels"].dtype == torch.long
        assert packed[idx]["input_ids"].tolist() == exp_ids
        assert packed[idx]["labels"].tolist() == exp_lbls


def test_packed_dataset_tensor_ownership_independence():
    """Mutating a source tensor after packing does not mutate packed outputs."""
    src_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    src_labels = torch.tensor([1, 2, 3], dtype=torch.long)

    class SingleTensorDataset(MockBaseSftDataset):
        def _load_data(self):
            return [{"input_ids": src_ids, "labels": src_labels}]

    packed = PackedSftDataset(
        base_dataset=SingleTensorDataset(dataset_name="mock", tokenizer=Mock()),
        max_seq_len=3,
        enable_padding=False,
        show_progress=False,
    )
    src_ids.fill_(999)
    assert packed[0]["input_ids"].tolist() == [1, 2, 3]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The view dev_try_recv and dev_wait_recv return."""

# The element types of the rows a view exposes, by NcclDataType name.
_ELEMENT_TYPES = ("BFLOAT16", "FLOAT16", "FLOAT32")


def _element_type(datatype):
    if datatype is None or datatype.name not in _ELEMENT_TYPES:
        raise TypeError(f"the view exposes rows of {', '.join(_ELEMENT_TYPES)}, not {datatype}")
    import cutlass

    return {"BFLOAT16": cutlass.BFloat16, "FLOAT16": cutlass.Float16, "FLOAT32": cutlass.Float32}[datatype.name]


class RecvView:
    """One local expert's received rows, or one tile of them (ncclEpDevRecvView_t).

    ``rows`` is the rows in recv_out and ``return_rows`` the same rows of return_in, which the kernel
    writes before it returns them: ``cute.Tensor`` s of (``valid_rows``, hidden). ``row_base`` is the
    first row's index in recv_out. Under the indexed policy recv_out holds row references:
    ``references`` addresses the first and ``sources`` the source entries they name; ``rows`` is not
    available there.
    """

    _fields = ("references", "row_base", "valid_rows", "wave_slot", "sources", "return_in")

    def __init__(self, references, row_base, valid_rows, wave_slot, sources, return_in, *, hidden, recv_datatype,
                 return_datatype):
        self.references = references
        self.row_base = row_base
        self.valid_rows = valid_rows
        self.wave_slot = wave_slot
        self.sources = sources
        self.return_in = return_in
        self.hidden = hidden
        self.recv_datatype = recv_datatype
        self.return_datatype = return_datatype

    def _tensor(self, datatype, address):
        dtype = _element_type(datatype)
        import cutlass.cute as cute

        pointer = cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=dtype.width // 8)
        return cute.make_tensor(pointer, cute.make_layout((self.valid_rows, self.hidden), stride=(self.hidden, 1)))

    @property
    def rows(self):
        return self._tensor(self.recv_datatype, self.references)

    @property
    def return_rows(self):
        width = _element_type(self.return_datatype).width // 8
        return self._tensor(self.return_datatype, self.return_in + self.row_base * (self.hidden * width))

    def __extract_mlir_values__(self):
        from cutlass.cutlass_dsl import extract_mlir_values

        return [item for name in self._fields for item in extract_mlir_values(getattr(self, name))]

    def __new_from_mlir_values__(self, values):
        from cutlass.cutlass_dsl import extract_mlir_values, new_from_mlir_values

        rebuilt = []
        for name in self._fields:
            value = getattr(self, name)
            count = len(extract_mlir_values(value))
            rebuilt.append(new_from_mlir_values(value, values[:count]))
            values = values[count:]
        return RecvView(*rebuilt, hidden=self.hidden, recv_datatype=self.recv_datatype,
                        return_datatype=self.return_datatype)

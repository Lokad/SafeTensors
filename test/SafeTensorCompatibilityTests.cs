using System;
using System.Collections.Generic;
using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Text;
using Lokad.SafeTensors;

namespace Lokad.SafeTensors.Tests;

public sealed class SafeTensorCompatibilityTests
{
    [Fact]
    public void SerializeSingleI32TensorMatchesReferenceBytes()
    {
        var data = new byte[16];
        var tensor = new SafeTensorTensor(
            name: "test",
            dtype: SafeTensorDtype.I32,
            shape: new long[] { 2, 2 },
            data: data);

        var serialized = SafeTensorSerializer.Serialize(new[] { tensor });

        var expected = BuildExpectedReferenceForI32_2x2();
        Assert.Equal(expected, serialized);
    }

    [Fact]
    public void SerializeEmptyTensorSetMatchesReferenceBytes()
    {
        var serialized = SafeTensorSerializer.Serialize(Array.Empty<SafeTensorTensor>());

        var expected = new byte[]
        {
            8, 0, 0, 0, 0, 0, 0, 0,
            (byte)'{', (byte)'}', (byte)' ', (byte)' ', (byte)' ', (byte)' ', (byte)' ', (byte)' ',
        };

        Assert.Equal(expected, serialized);
    }

    [Fact]
    public void SerializeEmptyTensorSetWithMetadataMatchesReferenceBytes()
    {
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["framework"] = "pt",
        };

        var serialized = SafeTensorSerializer.Serialize(Array.Empty<SafeTensorTensor>(), metadata);

        var header = Encoding.UTF8.GetBytes("{\"__metadata__\":{\"framework\":\"pt\"}}     ");
        Assert.Equal(40, header.Length);

        var expected =
            new byte[]
            {
                40, 0, 0, 0, 0, 0, 0, 0,
            }
            .Concat(header)
            .ToArray();

        Assert.Equal(expected, serialized);
    }

    [Fact]
    public void DeserializeRejectsInvalidOffsets()
    {
        var bytes = BuildExpectedReferenceForI32_2x2();

        var n = BitConverter.ToUInt64(bytes, 0);
        var header = Encoding.UTF8.GetString(bytes, 8, checked((int)n));
        header = header.Replace("[0,16]", "[1,17]", StringComparison.Ordinal);
        var mutated = Encoding.UTF8.GetBytes(header);
        Assert.Equal(checked((int)n), mutated.Length);
        mutated.CopyTo(bytes, 8);

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("invalid offsets", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeRejectsIncompleteBufferCoverage()
    {
        var bytes = BuildExpectedReferenceForI32_2x2();
        var truncated = bytes.AsSpan(0, bytes.Length - 1).ToArray();

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(truncated));
        Assert.Contains("fully cover", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void RoundtripSupportsMetadataAndMultipleTensors()
    {
        var tensorAData = new byte[]
        {
            0, 0, 128, 63,
            0, 0, 0, 64,
            0, 0, 64, 64,
            0, 0, 128, 64,
        };
        var tensorBData = new byte[] { 7, 8, 9 };

        var tensors = new[]
        {
            new SafeTensorTensor("b", SafeTensorDtype.U8, new long[] { 3 }, tensorBData),
            new SafeTensorTensor("a", SafeTensorDtype.F32, new long[] { 2, 2 }, tensorAData),
        };

        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["framework"] = "pt",
            ["producer"] = "lokad",
        };

        var bytes = SafeTensorSerializer.Serialize(tensors, metadata);
        var parsed = SafeTensorSerializer.Deserialize(bytes);

        Assert.Equal(2, parsed.Tensors.Count);
        Assert.Equal(new[] { "a", "b" }, parsed.Tensors.Select(static t => t.Name).ToArray());

        Assert.Equal("pt", parsed.Metadata["framework"]);
        Assert.Equal("lokad", parsed.Metadata["producer"]);

        Assert.Equal(tensorAData, parsed.GetTensorData("a").ToArray());
        Assert.Equal(tensorBData, parsed.GetTensorData("b").ToArray());
    }

    [Fact]
    public void DeserializeAcceptsHeaderOrderDifferentFromOffsetOrder()
    {
        var compactHeader = Encoding.UTF8.GetBytes(
            "{\"b\":{\"dtype\":\"I32\",\"shape\":[1],\"data_offsets\":[4,8]},\"a\":{\"dtype\":\"I32\",\"shape\":[1],\"data_offsets\":[0,4]}}");
        var header = compactHeader.ToArray();
        var paddedLength = ((header.Length + 7) / 8) * 8;
        Array.Resize(ref header, paddedLength);
        for (var i = compactHeader.Length; i < header.Length; i++)
        {
            header[i] = (byte)' ';
        }

        var bytes = new byte[8 + header.Length + 8];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(0, 8), (ulong)header.Length);
        header.CopyTo(bytes, 8);
        bytes[8 + header.Length + 0] = 1;
        bytes[8 + header.Length + 4] = 2;

        var parsed = SafeTensorSerializer.Deserialize(bytes);
        Assert.Equal(new[] { "a", "b" }, parsed.Tensors.Select(static t => t.Name).ToArray());
    }

    [Fact]
    public void WriteFileAndReadFileRoundtrip()
    {
        var path = Path.Combine(Path.GetTempPath(), "lokad-safetensors-" + Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            var tensor = new SafeTensorTensor(
                name: "weight",
                dtype: SafeTensorDtype.F32,
                shape: new long[] { 1, 2 },
                data: new byte[]
                {
                    0, 0, 0, 0,
                    0, 0, 128, 63,
                });

            SafeTensorSerializer.WriteFile(path, new[] { tensor });
            using var file = SafeTensorSerializer.ReadFile(path);

            Assert.True(file.Contains("weight"));
            Assert.Equal(tensor.Data.ToArray(), file.GetTensorData("weight").ToArray());
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void DeserializeRejectsHeaderTooLarge()
    {
        var bytes = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, SafeTensorSerializer.MaxHeaderSizeBytes + 1UL);

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("too large", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeRejectsHeaderTooSmall()
    {
        var bytes = new byte[7];
        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("too small", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeRejectsInvalidHeaderLengthForFileSize()
    {
        var bytes = new byte[8 + 3];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, 16);
        bytes[8] = (byte)'{';
        bytes[9] = (byte)'}';

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("invalid for file size", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeRejectsInvalidHeaderUtf8()
    {
        var header = new byte[] { (byte)'{', 0xFF, (byte)'}' };
        var bytes = BuildFile(header, data: Array.Empty<byte>());

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("invalid", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeRejectsInvalidHeaderJson()
    {
        var header = Encoding.UTF8.GetBytes("{]");
        var bytes = BuildFile(header, data: Array.Empty<byte>());

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("invalid", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeAcceptsWhitespacePaddedHeader()
    {
        var header = Encoding.UTF8.GetBytes("{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}   ");
        var bytes = BuildFile(header, data: new byte[] { 42 }, preserveHeaderBytes: true);

        var parsed = SafeTensorSerializer.Deserialize(bytes);
        Assert.True(parsed.Contains("x"));
        Assert.Equal(new byte[] { 42 }, parsed.GetTensorData("x").ToArray());
    }

    [Fact]
    public void DeserializeAcceptsScalarAndZeroSizedTensorShapes()
    {
        var scalarHeader = Encoding.UTF8.GetBytes("{\"scalar\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1]}}");
        var scalarBytes = BuildFile(scalarHeader, data: new byte[] { 7 });
        var scalar = SafeTensorSerializer.Deserialize(scalarBytes);
        Assert.Equal(Array.Empty<long>(), scalar.GetInfo("scalar").Shape);
        Assert.Equal(new byte[] { 7 }, scalar.GetTensorData("scalar").ToArray());

        var zeroSizedHeader = Encoding.UTF8.GetBytes("{\"empty\":{\"dtype\":\"F32\",\"shape\":[2,0,3],\"data_offsets\":[0,0]}}");
        var zeroSizedBytes = BuildFile(zeroSizedHeader, data: Array.Empty<byte>());
        var zeroSized = SafeTensorSerializer.Deserialize(zeroSizedBytes);
        Assert.Equal(new long[] { 2, 0, 3 }, zeroSized.GetInfo("empty").Shape);
        Assert.Empty(zeroSized.GetTensorData("empty").ToArray());
    }

    [Fact]
    public void DeserializeRejectsMalformedDataOffsetsShapes()
    {
        var header = Encoding.UTF8.GetBytes("{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1,2]}}");
        var bytes = BuildFile(header, data: new byte[] { 1 });

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("exactly two", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeRejectsShapeByteLengthOverflow()
    {
        var header = Encoding.UTF8.GetBytes("{\"x\":{\"dtype\":\"U8\",\"shape\":[9223372036854775807,9223372036854775807],\"data_offsets\":[0,1]}}");
        var bytes = BuildFile(header, data: new byte[] { 1 });

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("overflow", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void SerializationIsOrderInvariantForTensorsAndMetadata()
    {
        var tensorsA = new[]
        {
            new SafeTensorTensor("b", SafeTensorDtype.U8, new long[] { 1 }, new byte[] { 2 }),
            new SafeTensorTensor("a", SafeTensorDtype.U8, new long[] { 1 }, new byte[] { 1 }),
        };
        var tensorsB = new[]
        {
            new SafeTensorTensor("a", SafeTensorDtype.U8, new long[] { 1 }, new byte[] { 1 }),
            new SafeTensorTensor("b", SafeTensorDtype.U8, new long[] { 1 }, new byte[] { 2 }),
        };

        var metadataA = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["z"] = "last",
            ["a"] = "first",
        };
        var metadataB = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["a"] = "first",
            ["z"] = "last",
        };

        var bytesA = SafeTensorSerializer.Serialize(tensorsA, metadataA);
        var bytesB = SafeTensorSerializer.Serialize(tensorsB, metadataB);

        Assert.Equal(bytesA, bytesB);
    }

    [Fact]
    public void DeserializeRejectsDuplicateAndNonStringMetadataValues()
    {
        var duplicateHeader = Encoding.UTF8.GetBytes("{\"__metadata__\":{\"a\":\"x\",\"a\":\"y\"}}");
        var duplicateBytes = BuildFile(duplicateHeader, data: Array.Empty<byte>());
        var duplicateEx = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(duplicateBytes));
        Assert.Contains("duplicate", duplicateEx.Message, StringComparison.OrdinalIgnoreCase);

        var nonStringHeader = Encoding.UTF8.GetBytes("{\"__metadata__\":{\"a\":1}}");
        var nonStringBytes = BuildFile(nonStringHeader, data: Array.Empty<byte>());
        var nonStringEx = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(nonStringBytes));
        Assert.Contains("strings", nonStringEx.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void DeserializeRejectsUnsupportedDtypeTag()
    {
        var header = Encoding.UTF8.GetBytes("{\"x\":{\"dtype\":\"F8\",\"shape\":[1],\"data_offsets\":[0,1]}}");
        var bytes = BuildFile(header, data: new byte[] { 1 });

        var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.Deserialize(bytes));
        Assert.Contains("unsupported dtype", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ReadHeaderReturnsMetadataAndTensorInfos()
    {
        var path = Path.Combine(Path.GetTempPath(), "lokad-safetensors-header-" + Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            var tensors = new[]
            {
                new SafeTensorTensor("z", SafeTensorDtype.U8, new long[] { 3 }, new byte[] { 9, 8, 7 }),
                new SafeTensorTensor("a", SafeTensorDtype.F32, new long[] { 1 }, new byte[] { 0, 0, 128, 63 }),
            };

            var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["producer"] = "lokad",
                ["framework"] = "pt",
            };

            var bytes = SafeTensorSerializer.Serialize(tensors, metadata);
            File.WriteAllBytes(path, bytes);

            var header = SafeTensorSerializer.ReadHeader(path);

            Assert.Equal(bytes.Length, header.FileLength);
            Assert.Equal((long)BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(0, 8)), header.HeaderLength);
            Assert.Equal(8L + header.HeaderLength, header.DataSectionStart);
            Assert.Equal(new[] { "a", "z" }, header.Tensors.Select(static x => x.Name).ToArray());
            Assert.Equal("pt", header.Metadata["framework"]);
            Assert.Equal("lokad", header.Metadata["producer"]);
            Assert.True(header.Contains("a"));
            Assert.Equal(4L, header.GetInfo("a").DataLength);
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void ReadHeaderRejectsMissingFile()
    {
        var path = Path.Combine(Path.GetTempPath(), "lokad-safetensors-missing-" + Guid.NewGuid().ToString("N") + ".safetensors");
        Assert.Throws<FileNotFoundException>(() => SafeTensorSerializer.ReadHeader(path));
    }

    [Fact]
    public void ReadHeaderRejectsDataCoverageMismatch()
    {
        var path = Path.Combine(Path.GetTempPath(), "lokad-safetensors-bad-" + Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            var header = Encoding.UTF8.GetBytes("{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}");
            var bytes = BuildFile(header, data: Array.Empty<byte>());
            File.WriteAllBytes(path, bytes);

            var ex = Assert.Throws<SafeTensorFormatException>(() => SafeTensorSerializer.ReadHeader(path));
            Assert.Contains("fully cover", ex.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    private static byte[] BuildExpectedReferenceForI32_2x2()
    {
        var header = Encoding.UTF8.GetBytes("{\"test\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}    ");
        Assert.Equal(64, header.Length);

        return
        [
            64, 0, 0, 0, 0, 0, 0, 0,
            .. header,
            .. new byte[16],
        ];
    }

    private static byte[] BuildFile(byte[] header, byte[] data, bool preserveHeaderBytes = false)
    {
        ArgumentNullException.ThrowIfNull(header);
        ArgumentNullException.ThrowIfNull(data);

        var headerBytes = preserveHeaderBytes ? header : PadTo8(header);
        var bytes = new byte[8 + headerBytes.Length + data.Length];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(0, 8), (ulong)headerBytes.Length);
        headerBytes.CopyTo(bytes, 8);
        data.CopyTo(bytes, 8 + headerBytes.Length);
        return bytes;
    }

    private static byte[] PadTo8(byte[] bytes)
    {
        var remainder = bytes.Length % 8;
        if (remainder == 0)
        {
            return bytes.ToArray();
        }

        var padded = new byte[bytes.Length + (8 - remainder)];
        bytes.CopyTo(padded, 0);
        for (var i = bytes.Length; i < padded.Length; i++)
        {
            padded[i] = (byte)' ';
        }

        return padded;
    }
}

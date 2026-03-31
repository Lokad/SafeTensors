using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace Lokad.SafeTensors;

public static class SafeTensorSerializer
{
    public const int MaxHeaderSizeBytes = 100_000_000;

    private const int HeaderLengthFieldBytes = sizeof(ulong);

    public static void WriteFile(
        string path,
        IEnumerable<SafeTensorTensor> tensors,
        IReadOnlyDictionary<string, string>? metadata = null)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("Path must be non-empty.", nameof(path));
        }

        ArgumentNullException.ThrowIfNull(tensors);

        var fullPath = Path.GetFullPath(path);
        var directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrWhiteSpace(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var normalized = NormalizeTensors(tensors);
        var header = BuildHeader(normalized, metadata);

        using var stream = new FileStream(fullPath, FileMode.Create, FileAccess.Write, FileShare.None);
        Span<byte> headerLengthBytes = stackalloc byte[HeaderLengthFieldBytes];
        BinaryPrimitives.WriteUInt64LittleEndian(headerLengthBytes, (ulong)header.Length);
        stream.Write(headerLengthBytes);
        stream.Write(header);

        for (var i = 0; i < normalized.Count; i++)
        {
            stream.Write(normalized[i].Tensor.Data.Span);
        }
    }

    public static SafeTensorFile ReadFile(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("Path must be non-empty.", nameof(path));
        }

        var fullPath = Path.GetFullPath(path);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"SafeTensor file '{fullPath}' does not exist.", fullPath);
        }

        ParsedFile parsed;
        using (var stream = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            parsed = ParseFile(stream);
        }

        return new SafeTensorFile(
            new SafeTensorMemoryMappedStorage(fullPath),
            parsed.DataSectionStart,
            parsed.Tensors,
            parsed.Metadata);
    }

    public static SafeTensorHeader ReadHeader(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("Path must be non-empty.", nameof(path));
        }

        var fullPath = Path.GetFullPath(path);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"SafeTensor file '{fullPath}' does not exist.", fullPath);
        }

        using var stream = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        var parsed = ParseFile(stream);

        return new SafeTensorHeader(
            fileLength: parsed.FileLength,
            headerLength: parsed.HeaderLength,
            dataSectionStart: parsed.DataSectionStart,
            tensors: parsed.Tensors,
            metadata: parsed.Metadata);
    }

    public static byte[] Serialize(
        IEnumerable<SafeTensorTensor> tensors,
        IReadOnlyDictionary<string, string>? metadata = null)
    {
        ArgumentNullException.ThrowIfNull(tensors);

        var normalized = NormalizeTensors(tensors);
        var header = BuildHeader(normalized, metadata);

        var dataSize = 0UL;
        for (var i = 0; i < normalized.Count; i++)
        {
            dataSize = checked(dataSize + (ulong)normalized[i].Tensor.Data.Length);
        }

        var totalSize = checked(HeaderLengthFieldBytes + (ulong)header.Length + dataSize);
        if (totalSize > int.MaxValue)
        {
            throw new SafeTensorFormatException("Serialized file exceeds maximum supported in-memory size.");
        }

        var output = new byte[(int)totalSize];
        BinaryPrimitives.WriteUInt64LittleEndian(output.AsSpan(0, HeaderLengthFieldBytes), (ulong)header.Length);
        header.CopyTo(output.AsSpan(HeaderLengthFieldBytes));

        var cursor = HeaderLengthFieldBytes + header.Length;
        for (var i = 0; i < normalized.Count; i++)
        {
            var data = normalized[i].Tensor.Data.Span;
            data.CopyTo(output.AsSpan(cursor));
            cursor += data.Length;
        }

        return output;
    }

    public static SafeTensorFile Deserialize(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < HeaderLengthFieldBytes)
        {
            throw new SafeTensorFormatException("Header is too small.");
        }

        var headerLength = BinaryPrimitives.ReadUInt64LittleEndian(bytes[..HeaderLengthFieldBytes]);
        if (headerLength > MaxHeaderSizeBytes)
        {
            throw new SafeTensorFormatException("Header is too large.");
        }

        var fullHeaderEnd = checked((ulong)HeaderLengthFieldBytes + headerLength);
        if (fullHeaderEnd > (ulong)bytes.Length)
        {
            throw new SafeTensorFormatException("Header length is invalid for file size.");
        }

        var headerSpan = bytes.Slice(HeaderLengthFieldBytes, checked((int)headerLength));
        if (headerSpan.Length == 0)
        {
            throw new SafeTensorFormatException("Header is empty.");
        }

        if (headerSpan[0] != (byte)'{')
        {
            throw new SafeTensorFormatException("Header must start with '{'.");
        }

        var parsed = ParseHeader(headerSpan);

        var dataLength = checked((ulong)bytes.Length - fullHeaderEnd);
        ValidateOffsetsAndSizes(parsed.Tensors, dataLength);

        var tensorInfos = BuildTensorInfos(parsed.Tensors);
        var metadata = BuildMetadataView(parsed.Metadata);

        return new SafeTensorFile(new SafeTensorInMemoryStorage(bytes.ToArray()), checked((long)fullHeaderEnd), tensorInfos, metadata);
    }

    private static ParsedFile ParseFile(Stream stream)
    {
        if (stream.Length < HeaderLengthFieldBytes)
        {
            throw new SafeTensorFormatException("Header is too small.");
        }

        Span<byte> headerLengthBytes = stackalloc byte[HeaderLengthFieldBytes];
        stream.ReadExactly(headerLengthBytes);

        var headerLength = BinaryPrimitives.ReadUInt64LittleEndian(headerLengthBytes);
        if (headerLength > MaxHeaderSizeBytes)
        {
            throw new SafeTensorFormatException("Header is too large.");
        }

        var fullHeaderEnd = checked((ulong)HeaderLengthFieldBytes + headerLength);
        if (fullHeaderEnd > (ulong)stream.Length)
        {
            throw new SafeTensorFormatException("Header length is invalid for file size.");
        }

        var headerSpan = new byte[checked((int)headerLength)];
        stream.ReadExactly(headerSpan);
        if (headerSpan.Length == 0)
        {
            throw new SafeTensorFormatException("Header is empty.");
        }

        if (headerSpan[0] != (byte)'{')
        {
            throw new SafeTensorFormatException("Header must start with '{'.");
        }

        var parsedHeader = ParseHeader(headerSpan);
        var dataLength = checked((ulong)stream.Length - fullHeaderEnd);
        ValidateOffsetsAndSizes(parsedHeader.Tensors, dataLength);

        return new ParsedFile(
            FileLength: stream.Length,
            HeaderLength: checked((long)headerLength),
            DataSectionStart: checked((long)fullHeaderEnd),
            Tensors: BuildTensorInfos(parsedHeader.Tensors),
            Metadata: BuildMetadataView(parsedHeader.Metadata));
    }

    private static IReadOnlyList<PreparedTensor> NormalizeTensors(IEnumerable<SafeTensorTensor> tensors)
    {
        var list = tensors.ToList();
        var seen = new HashSet<string>(StringComparer.Ordinal);

        for (var i = 0; i < list.Count; i++)
        {
            var tensor = list[i] ?? throw new ArgumentNullException(nameof(tensors), $"Tensor at index {i} is null.");
            if (!seen.Add(tensor.Name))
            {
                throw new SafeTensorFormatException($"Duplicate tensor name '{tensor.Name}'.");
            }
        }

        list.Sort(static (left, right) => StringComparer.Ordinal.Compare(left.Name, right.Name));

        var prepared = new List<PreparedTensor>(list.Count);
        ulong offset = 0;

        for (var i = 0; i < list.Count; i++)
        {
            var tensor = list[i];
            var length = (ulong)tensor.Data.Length;
            prepared.Add(new PreparedTensor(tensor, offset, checked(offset + length)));
            offset = checked(offset + length);
        }

        return prepared;
    }

    private static byte[] BuildHeader(IReadOnlyList<PreparedTensor> tensors, IReadOnlyDictionary<string, string>? metadata)
    {
        var buffer = new ArrayBufferWriter<byte>();
        using var writer = new Utf8JsonWriter(buffer);

        writer.WriteStartObject();

        if (metadata is not null && metadata.Count > 0)
        {
            writer.WritePropertyName("__metadata__");
            writer.WriteStartObject();

            foreach (var pair in metadata.OrderBy(static x => x.Key, StringComparer.Ordinal))
            {
                if (string.IsNullOrWhiteSpace(pair.Key))
                {
                    throw new SafeTensorFormatException("Metadata keys must be non-empty.");
                }

                writer.WriteString(pair.Key, pair.Value ?? string.Empty);
            }

            writer.WriteEndObject();
        }

        for (var i = 0; i < tensors.Count; i++)
        {
            var tensor = tensors[i];
            writer.WritePropertyName(tensor.Tensor.Name);
            writer.WriteStartObject();
            writer.WriteString("dtype", tensor.Tensor.Dtype.ToTag());

            writer.WritePropertyName("shape");
            writer.WriteStartArray();
            for (var d = 0; d < tensor.Tensor.Shape.Length; d++)
            {
                writer.WriteNumberValue(tensor.Tensor.Shape[d]);
            }

            writer.WriteEndArray();

            writer.WritePropertyName("data_offsets");
            writer.WriteStartArray();
            writer.WriteNumberValue(tensor.OffsetBegin);
            writer.WriteNumberValue(tensor.OffsetEnd);
            writer.WriteEndArray();

            writer.WriteEndObject();
        }

        writer.WriteEndObject();
        writer.Flush();

        var bytes = buffer.WrittenSpan.ToArray();
        if (bytes.Length > MaxHeaderSizeBytes)
        {
            throw new SafeTensorFormatException("Header is too large.");
        }

        var aligned = AlignTo8(bytes);
        if (aligned.Length > MaxHeaderSizeBytes)
        {
            throw new SafeTensorFormatException("Header is too large.");
        }

        return aligned;
    }

    private static byte[] AlignTo8(byte[] header)
    {
        var remainder = header.Length % HeaderLengthFieldBytes;
        if (remainder == 0)
        {
            return header;
        }

        var targetLength = checked(header.Length + (HeaderLengthFieldBytes - remainder));
        var aligned = new byte[targetLength];
        header.CopyTo(aligned, 0);
        for (var i = header.Length; i < aligned.Length; i++)
        {
            aligned[i] = (byte)' ';
        }

        return aligned;
    }

    private static ParsedHeader ParseHeader(ReadOnlySpan<byte> headerSpan)
    {
        try
        {
            var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
            var tensors = new List<ParsedTensor>();

            var reader = new Utf8JsonReader(headerSpan, isFinalBlock: true, state: default);
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                throw new SafeTensorFormatException("Header root must be a JSON object.");
            }

            var rootKeys = new HashSet<string>(StringComparer.Ordinal);

            while (reader.Read())
            {
                if (reader.TokenType == JsonTokenType.EndObject)
                {
                    break;
                }

                if (reader.TokenType != JsonTokenType.PropertyName)
                {
                    throw new SafeTensorFormatException("Header must contain named properties only.");
                }

                var key = reader.GetString() ?? throw new SafeTensorFormatException("Header property name cannot be null.");
                if (!rootKeys.Add(key))
                {
                    throw new SafeTensorFormatException($"Duplicate header key '{key}'.");
                }

                if (!reader.Read())
                {
                    throw new SafeTensorFormatException("Unexpected end of header JSON.");
                }

                if (string.Equals(key, "__metadata__", StringComparison.Ordinal))
                {
                    ParseMetadataObject(ref reader, metadata);
                    continue;
                }

                tensors.Add(ParseTensorObject(ref reader, key));
            }

            while (reader.Read())
            {
                if (reader.TokenType is JsonTokenType.Comment or JsonTokenType.None)
                {
                    continue;
                }

                throw new SafeTensorFormatException("Header contains trailing non-whitespace content.");
            }

            return new ParsedHeader(metadata, tensors);
        }
        catch (JsonException ex)
        {
            throw new SafeTensorFormatException("Header JSON is invalid.", ex);
        }
    }

    private static void ParseMetadataObject(ref Utf8JsonReader reader, Dictionary<string, string> metadata)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
        {
            throw new SafeTensorFormatException("__metadata__ must be a JSON object.");
        }

        var keys = new HashSet<string>(StringComparer.Ordinal);

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
            {
                return;
            }

            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new SafeTensorFormatException("__metadata__ must only contain string properties.");
            }

            var key = reader.GetString() ?? throw new SafeTensorFormatException("__metadata__ key cannot be null.");
            if (!keys.Add(key))
            {
                throw new SafeTensorFormatException($"Duplicate __metadata__ key '{key}'.");
            }

            if (!reader.Read() || reader.TokenType != JsonTokenType.String)
            {
                throw new SafeTensorFormatException("__metadata__ values must be strings.");
            }

            metadata.Add(key, reader.GetString() ?? string.Empty);
        }

        throw new SafeTensorFormatException("__metadata__ object was not closed.");
    }

    private static ParsedTensor ParseTensorObject(ref Utf8JsonReader reader, string tensorName)
    {
        if (reader.TokenType != JsonTokenType.StartObject)
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' entry must be a JSON object.");
        }

        string? dtypeTag = null;
        var shape = new List<long>();
        ulong? offsetBegin = null;
        ulong? offsetEnd = null;

        var keys = new HashSet<string>(StringComparer.Ordinal);

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
            {
                break;
            }

            if (reader.TokenType != JsonTokenType.PropertyName)
            {
                throw new SafeTensorFormatException($"Tensor '{tensorName}' entry is malformed.");
            }

            var key = reader.GetString() ?? throw new SafeTensorFormatException($"Tensor '{tensorName}' field name cannot be null.");
            if (!keys.Add(key))
            {
                throw new SafeTensorFormatException($"Tensor '{tensorName}' has duplicate field '{key}'.");
            }

            if (!reader.Read())
            {
                throw new SafeTensorFormatException($"Tensor '{tensorName}' has an unexpected end of JSON.");
            }

            switch (key)
            {
                case "dtype":
                    if (reader.TokenType != JsonTokenType.String)
                    {
                        throw new SafeTensorFormatException($"Tensor '{tensorName}' dtype must be a string.");
                    }

                    dtypeTag = reader.GetString();
                    break;

                case "shape":
                    ParseShapeArray(ref reader, tensorName, shape);
                    break;

                case "data_offsets":
                    ParseOffsetsArray(ref reader, tensorName, out var begin, out var end);
                    offsetBegin = begin;
                    offsetEnd = end;
                    break;

                default:
                    throw new SafeTensorFormatException($"Tensor '{tensorName}' has unsupported field '{key}'.");
            }
        }

        if (!SafeTensorDtypeExtensions.TryParseTag(dtypeTag, out var dtype))
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' has unsupported dtype '{dtypeTag}'.");
        }

        if (!offsetBegin.HasValue || !offsetEnd.HasValue)
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' is missing data_offsets.");
        }

        var shapeArray = shape.ToArray();
        SafeTensorTensor.ValidateShape(shapeArray);

        return new ParsedTensor(tensorName, dtype, shapeArray, offsetBegin.Value, offsetEnd.Value);
    }

    private static void ParseShapeArray(ref Utf8JsonReader reader, string tensorName, List<long> shape)
    {
        if (reader.TokenType != JsonTokenType.StartArray)
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' shape must be an array.");
        }

        shape.Clear();

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndArray)
            {
                return;
            }

            if (reader.TokenType != JsonTokenType.Number || !reader.TryGetInt64(out var dim) || dim < 0)
            {
                throw new SafeTensorFormatException($"Tensor '{tensorName}' shape dimensions must be non-negative integers.");
            }

            shape.Add(dim);
        }

        throw new SafeTensorFormatException($"Tensor '{tensorName}' shape array was not closed.");
    }

    private static void ParseOffsetsArray(ref Utf8JsonReader reader, string tensorName, out ulong begin, out ulong end)
    {
        begin = 0;
        end = 0;

        if (reader.TokenType != JsonTokenType.StartArray)
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' data_offsets must be an array.");
        }

        if (!reader.Read() || reader.TokenType != JsonTokenType.Number || !reader.TryGetUInt64(out begin))
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' data_offsets[0] must be an unsigned integer.");
        }

        if (!reader.Read() || reader.TokenType != JsonTokenType.Number || !reader.TryGetUInt64(out end))
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' data_offsets[1] must be an unsigned integer.");
        }

        if (!reader.Read() || reader.TokenType != JsonTokenType.EndArray)
        {
            throw new SafeTensorFormatException($"Tensor '{tensorName}' data_offsets must contain exactly two values.");
        }
    }

    private static void ValidateOffsetsAndSizes(IReadOnlyList<ParsedTensor> tensors, ulong dataLength)
    {
        try
        {
            var ordered = tensors.OrderBy(static x => x.OffsetBegin, Comparer<ulong>.Default).ToArray();

            var cursor = 0UL;
            for (var i = 0; i < ordered.Length; i++)
            {
                var tensor = ordered[i];
                if (tensor.OffsetBegin != cursor || tensor.OffsetEnd < tensor.OffsetBegin)
                {
                    throw new SafeTensorFormatException($"Tensor '{tensor.Name}' has invalid offsets.");
                }

                var expectedBytes = SafeTensorTensor.ComputeByteLength(tensor.Shape, tensor.Dtype);
                var actualBytes = tensor.OffsetEnd - tensor.OffsetBegin;
                if (actualBytes != expectedBytes)
                {
                    throw new SafeTensorFormatException($"Tensor '{tensor.Name}' size does not match shape and dtype.");
                }

                cursor = tensor.OffsetEnd;
            }

            if (cursor != dataLength)
            {
                throw new SafeTensorFormatException("Tensor offsets do not fully cover the file data section.");
            }
        }
        catch (OverflowException ex)
        {
            throw new SafeTensorFormatException("Tensor shape causes byte-size overflow.", ex);
        }
    }

    private static SafeTensorInfo[] BuildTensorInfos(IReadOnlyList<ParsedTensor> tensors)
    {
        return tensors
            .OrderBy(static x => x.OffsetBegin, Comparer<ulong>.Default)
            .Select(static x => new SafeTensorInfo(
                x.Name,
                x.Dtype,
                x.Shape,
                checked((long)x.OffsetBegin),
                checked((long)(x.OffsetEnd - x.OffsetBegin))))
            .ToArray();
    }

    private static IReadOnlyDictionary<string, string> BuildMetadataView(Dictionary<string, string> metadata)
    {
        return new ReadOnlyDictionary<string, string>(
            new SortedDictionary<string, string>(metadata, StringComparer.Ordinal));
    }

    private readonly record struct PreparedTensor(
        SafeTensorTensor Tensor,
        ulong OffsetBegin,
        ulong OffsetEnd);

    private readonly record struct ParsedTensor(
        string Name,
        SafeTensorDtype Dtype,
        long[] Shape,
        ulong OffsetBegin,
        ulong OffsetEnd);

    private readonly record struct ParsedHeader(
        Dictionary<string, string> Metadata,
        List<ParsedTensor> Tensors);

    private readonly record struct ParsedFile(
        long FileLength,
        long HeaderLength,
        long DataSectionStart,
        SafeTensorInfo[] Tensors,
        IReadOnlyDictionary<string, string> Metadata);
}

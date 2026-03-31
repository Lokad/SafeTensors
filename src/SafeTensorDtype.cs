using System;

namespace Lokad.SafeTensors;

public enum SafeTensorDtype
{
    Bool = 0,
    U8 = 1,
    I8 = 2,
    U16 = 3,
    I16 = 4,
    U32 = 5,
    I32 = 6,
    U64 = 7,
    I64 = 8,
    F16 = 9,
    BF16 = 10,
    F32 = 11,
    F64 = 12,
}

public static class SafeTensorDtypeExtensions
{
    public static string ToTag(this SafeTensorDtype dtype)
    {
        return dtype switch
        {
            SafeTensorDtype.Bool => "BOOL",
            SafeTensorDtype.U8 => "U8",
            SafeTensorDtype.I8 => "I8",
            SafeTensorDtype.U16 => "U16",
            SafeTensorDtype.I16 => "I16",
            SafeTensorDtype.U32 => "U32",
            SafeTensorDtype.I32 => "I32",
            SafeTensorDtype.U64 => "U64",
            SafeTensorDtype.I64 => "I64",
            SafeTensorDtype.F16 => "F16",
            SafeTensorDtype.BF16 => "BF16",
            SafeTensorDtype.F32 => "F32",
            SafeTensorDtype.F64 => "F64",
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), "Unsupported safe tensor dtype."),
        };
    }

    public static int SizeInBytes(this SafeTensorDtype dtype)
    {
        return dtype switch
        {
            SafeTensorDtype.Bool => 1,
            SafeTensorDtype.U8 => 1,
            SafeTensorDtype.I8 => 1,
            SafeTensorDtype.U16 => 2,
            SafeTensorDtype.I16 => 2,
            SafeTensorDtype.U32 => 4,
            SafeTensorDtype.I32 => 4,
            SafeTensorDtype.U64 => 8,
            SafeTensorDtype.I64 => 8,
            SafeTensorDtype.F16 => 2,
            SafeTensorDtype.BF16 => 2,
            SafeTensorDtype.F32 => 4,
            SafeTensorDtype.F64 => 8,
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), "Unsupported safe tensor dtype."),
        };
    }

    public static bool TryParseTag(string? tag, out SafeTensorDtype dtype)
    {
        if (string.IsNullOrWhiteSpace(tag))
        {
            dtype = default;
            return false;
        }

        switch (tag.Trim())
        {
            case "BOOL":
                dtype = SafeTensorDtype.Bool;
                return true;
            case "U8":
                dtype = SafeTensorDtype.U8;
                return true;
            case "I8":
                dtype = SafeTensorDtype.I8;
                return true;
            case "U16":
                dtype = SafeTensorDtype.U16;
                return true;
            case "I16":
                dtype = SafeTensorDtype.I16;
                return true;
            case "U32":
                dtype = SafeTensorDtype.U32;
                return true;
            case "I32":
                dtype = SafeTensorDtype.I32;
                return true;
            case "U64":
                dtype = SafeTensorDtype.U64;
                return true;
            case "I64":
                dtype = SafeTensorDtype.I64;
                return true;
            case "F16":
                dtype = SafeTensorDtype.F16;
                return true;
            case "BF16":
                dtype = SafeTensorDtype.BF16;
                return true;
            case "F32":
                dtype = SafeTensorDtype.F32;
                return true;
            case "F64":
                dtype = SafeTensorDtype.F64;
                return true;
            default:
                dtype = default;
                return false;
        }
    }
}

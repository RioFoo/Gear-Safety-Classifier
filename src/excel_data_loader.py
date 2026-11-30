import zipfile
import xml.etree.ElementTree as ET
import pandas as pd


def load_excel(path):
    """Read the first sheet of an .xlsx file as a numeric DataFrame."""
    try:
        return pd.read_excel(path)
    except ImportError:
        pass

    # Fallback reader using Python's built-in zipfile and xml libraries
    ns_uri = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns = {"m": ns_uri}

    with zipfile.ZipFile(path) as zf:
        strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                strings.append("".join(t.text or "" for t in si.iter(f"{{{ns_uri}}}t")))

        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in sheet.findall(".//m:row", ns):
            row_map = {}
            for cell in row.findall("m:c", ns):
                col = "".join(ch for ch in cell.attrib.get("r", "") if ch.isalpha())
                val_node = cell.find("m:v", ns)
                val = val_node.text if val_node is not None else None
                if cell.attrib.get("t") == "s" and val is not None:
                    val = strings[int(val)]
                row_map[col] = val
            rows.append(row_map)

    cols = sorted({k for r in rows for k in r}, key=lambda c: (len(c), c))
    table = [[r.get(c) for c in cols] for r in rows]
    df = pd.DataFrame(table[1:], columns=table[0])
    return df.apply(pd.to_numeric)

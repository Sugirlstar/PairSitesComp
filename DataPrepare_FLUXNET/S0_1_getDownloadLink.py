# from the html file "Download AmeriFlux Data.html", extract all links pointing to fluxdata.org
# The file is saved directly from the browser for the website: https://ameriflux.lbl.gov/data/download-data/

from pathlib import Path
from bs4 import BeautifulSoup
import re

html_file = Path("Download_AmeriFlux_Data_Fluxnet.html")

out_all = Path("ameriflux_all_urls.txt")
out_zip = Path("ameriflux_zip_urls.txt")
out_wget = Path("download_ameriflux.sh")

html = html_file.read_text(encoding="utf-8", errors="ignore")
soup = BeautifulSoup(html, "html.parser")

downloads = []

# --------------------------------------------------
# 1. Extract all normal download links
# --------------------------------------------------

for a in soup.find_all("a", href=True):

    href = a["href"]
    text = a.get_text(strip=True)

    if "ftp.fluxdata.org" in href:
        downloads.append((text, href))

# --------------------------------------------------
# 2. Extract README and License links
# --------------------------------------------------

special_names = {
    "README",
    "Requested_Files",
    "Citations_for_Site_Data",
    "Team_Contacts_for_Site_Data",
    "AmeriFlux_CC-BY-4.0_Data_License",
    "AA-Flx_BIF"
}

for a in soup.find_all("a", href=True):

    text = a.get_text(strip=True)
    href = a["href"]

    if text in special_names:
        downloads.append((text, href))

# --------------------------------------------------
# 3. Remove duplicates while preserving order
# --------------------------------------------------

seen = set()
downloads_unique = []

for text, href in downloads:

    if href not in seen:
        seen.add(href)
        downloads_unique.append((text, href))

downloads = downloads_unique

# --------------------------------------------------
# 4. Save URL lists
# --------------------------------------------------

urls = [href for _, href in downloads]

zip_urls = [u for u in urls if ".zip" in u]
bif_urls = [u for u in urls if ".xlsx" in u]

out_all.write_text("\n".join(urls) + "\n")
out_zip.write_text("\n".join(zip_urls) + "\n")

# --------------------------------------------------
# 5. Generate wget script
# --------------------------------------------------

with out_wget.open("w") as f:

    f.write("#!/bin/bash\n")
    f.write("set -e\n\n")

    f.write("mkdir -p /scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET/\n")
    f.write("cd /scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET/\n\n")

    for text, url in downloads:

        clean_name = re.sub(r"\?.*$", "", url).split("/")[-1]

        if clean_name == "":
            clean_name = text

        f.write(
            f'wget -c -O "{clean_name}" "{url}"\n'
        )

print(f"Found total URLs: {len(urls)}")
print(f"Found zip URLs:   {len(zip_urls)}")
print(f"Found BIF URLs:   {len(bif_urls)}")
print(f"Wrote: {out_all}")
print(f"Wrote: {out_zip}")
print(f"Wrote: {out_wget}")

# --------------------------------------------------
# 6. Report special files that cannot be extracted
# --------------------------------------------------

print("\nNOTE:")
print("Requested_Files, Citations_for_Site_Data, and Team_Contacts_for_Site_Data")
print("are generated dynamically by JavaScript and do not have direct href links")
print("in the saved HTML file.")
print("Download those manually from the browser if needed.")


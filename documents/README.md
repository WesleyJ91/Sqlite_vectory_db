# Example CFR documents

Downloaded/created for local ingestion tests.

## Available documents

- `documents/raw/cfr/10-cfr-part-74-2025.pdf`
  - Source: GovInfo annual CFR PDF
  - URL: https://www.govinfo.gov/content/pkg/CFR-2025-title10-vol2/pdf/CFR-2025-title10-vol2-part74.pdf
  - Citation: 10 CFR Part 74, Material Control and Accounting of Special Nuclear Material

- `documents/raw/cfr/10-cfr-part-74-2025-converted.docx`
  - Locally converted from the downloaded GovInfo PDF so DOCX ingestion can be exercised with the same regulatory content.

- `documents/raw/cfr/CFR-2024-title49-vol1.pdf` through `documents/raw/cfr/CFR-2024-title49-vol9.pdf`
  - Source: GovInfo annual CFR PDFs
  - URLs: listed in `documents/source/49-cfr-2024-source.txt`
  - Citation: 49 CFR, Transportation, 2024 annual edition, volumes 1-9, revised as of October 1, 2024
  - Notes: full Title 49 is included as nine official annual CFR PDF volumes for offline local search.

- `documents/raw/nmmss/nmmss-users-guide-rev-2.1-ac1-dec2022.pdf`
  - Source: Department of Energy / NNSA NMMSS page
  - URL: https://www.energy.gov/sites/default/files/2023-10/Final%20Nuclear%20Materials%20Management%20and%20Safeguards%20System%20Users%20Guide%20_Rev.%202.1_AC1%20Dec2022.pdf
  - Citation: Nuclear Materials Management and Safeguards System (NMMSS) Users Guide, Rev. 2.1, Administrative Change 1, December 2022
  - Source notes: `documents/source/nmmss-users-guide-source.txt`

- `documents/raw/nmmss/NMMSS Users Guide_Feb 2024.pdf`
  - User-provided USB document for local testing.

- `documents/raw/nmmss/NUREG 6 v 9.pdf`
  - User-provided USB document for local testing.

- `documents/raw/nmmss/NUREG 7 v 8.pdf`
  - User-provided USB document for local testing.

## 10 CFR Part 49 note

I could not download 10 CFR Part 49 because it does not appear to exist in current Title 10 Chapter I.
The eCFR structure for 2026-07-02 shows nearby parts jumping from Part 40 to Part 50.

Evidence files:

- `documents/source/title-10-structure-2026-07-02.json`
- `documents/source/10-cfr-part-49-unavailable.txt`
- `documents/source/10-cfr-part-49-govinfo-attempt.html`

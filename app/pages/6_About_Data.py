"""Sources, method and limits in plain words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.components.cards import footer, page
from app.components.data_access import meta
from app.components.monitoring import data_checks

page("About", "info")
m = meta()
st.title("About the data and the method")
left, right = st.columns(2, gap="large")
left.markdown(f"""
### Where the data comes from
All data is public and comes from **NHTSA**, the US road safety regulator: owner complaints, recalls and defect investigations
([source](https://www.nhtsa.gov/nhtsa-datasets-and-apis)). Downloaded on {m['data_downloaded']}.

- **{m['complaints']:,}** complaints, received from 2013 to {m['last_complaint']}
- **{m['recalls']:,}** recalls of the 25 most reported makes

### How it works
1. Repeated rows are marked and counted once, names are unified, and personal data is left out.
2. An AI text model groups complaints that describe the same failure. **{m['issues']} issues** are monitored.
3. Every issue is counted per month for every vehicle and model-year group.
4. A model ranks them. It has learned from past years which signals were followed by a recall.
5. The 20 strongest new ones become warnings each month.

### How it is tested
The past is replayed month by month. A warning may only use complaints received before its date. Tests in the code check that
changing later data never changes an earlier warning.
""")
right.markdown("""
### What you should know
- **Complaints are not verified.** Anyone can file one, and they can be wrong.
- **More complaints do not mean a worse car.** Popular and older cars get more of them.
- **Many recalls leave no trace in complaints,** for example wrong labels or parts that only matter in a crash.
- **US data only.** The method could be used elsewhere with local data.
- **New kinds of problems are harder.** Issues were learned from complaints up to 2021. The share that fits no known issue grew
  from 11% in 2022 to 17% in 2026.
- **Hand checks were done by an AI assistant,** not yet by a person: 77 of 100 issues describe one failure, and 19 of 50
  warnings matched the recalled failure.

### Privacy
The columns with vehicle identification numbers, names, towns and dealers are never loaded. Phone numbers, e-mail addresses,
street addresses, web addresses and names of people that are recognised inside the texts are masked. Only short extracts are shown; they can still mention a place.

### Code
[github.com/dhakshithamohanrao/RecallRadar](https://github.com/dhakshithamohanrao/RecallRadar)
""")
data_checks()
footer()

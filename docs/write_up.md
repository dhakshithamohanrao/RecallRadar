# RecallRadar in one page

**Problem.** When a car has a hidden defect, owners complain one by one to the US regulator NHTSA. Each
complaint looks like a single case. The recall often comes much later. Can the complaints show it earlier?

**Approach.** 866,033 public complaints from 2013 to December 2026. A text model turns each complaint into
numbers, so that complaints about the same failure end up in the same group, even when owners use different words.
Every group is counted per month and vehicle. A model that has learned from earlier years ranks the groups,
and the 20 strongest new ones become warnings each month.

**Test.** The years 2022 to 2025 were replayed month by month. A warning could only use complaints received
before its date. All methods, simple and complex, had the same 20 warnings a month. 1,420 real recalls were the
answer key.

![Results of all methods](screenshots/results.png)

**Result.** 14.5% of the recalls had a warning on the same vehicle and component in the year before. The
best simple method reached 11.4%, random warnings 8.7%.

**What I had to correct.**
- A third of the warnings concerned problems where a recall or investigation already existed. Counting only
  new warnings, 7.3% of the recalls were caught, against about 6% for simple methods and 4% at random.
- Same component is not same failure. Of 50 caught recalls read one by one, 38% of the warnings described
  the failure that was recalled. This reading was done by an AI assistant and needs a human check.
- The expensive part, grouping by meaning, did not catch more recalls than the official component labels. It
  only makes the warnings easier to understand.

**Is it luck?** It beats random warnings in every year from 2018 to 2026 and in all 16 tested settings. But for new warnings
the lead over simple methods may be chance. And when artificial defects were planted in the data, the main method found only 26%
of the clear ones, a plain growth test 96%: the ranking has learned which cars and parts usually get recalled, and overlooks new problems.

**What I learned.** Most recalls start from data that only manufacturers have. Public complaints are a weak but
real signal. Comparing against simple and random methods was worth more than any extra model: without it, "28% of
warnings were right" would have sounded far better than it is.

Live dashboard: [recallradar.streamlit.app](https://recallradar.streamlit.app)
Code and all results: [github.com/dhakshithamohanrao/RecallRadar](https://github.com/dhakshithamohanrao/RecallRadar)

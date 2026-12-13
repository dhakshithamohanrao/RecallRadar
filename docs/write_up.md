# RecallRadar in one page

**Problem.** When a car has a hidden defect, owners complain one by one to the US regulator NHTSA. Each
complaint looks like a single case. The recall often comes much later. Can the complaints show it earlier?

**Approach.** 866,033 public complaints from 2013 to December 2026. A text model turns each complaint into
numbers, so that complaints about the same failure end up in the same group, even when owners use different words.
Every group is counted per month and vehicle. Each month brings 20 warnings: 15 from a model that has learned from earlier
years which signals were followed by recalls, and 5 for the fastest growing problems. Problems with a recent recall or investigation are skipped.

**Test.** The years 2022 to 2025 were replayed month by month. A warning could only use complaints received
before its date. All methods, simple and complex, had the same 20 warnings a month. 1,420 real recalls were the
answer key.

![Results of all methods](screenshots/results.png)

**Result.** 8.9% of the recalls had a new warning on the same vehicle and component in the year before. A simple method
reached 7.7%, random warnings 5.4%. One warning in six proved right.

**What I had to correct.**
- The first version looked better: 14.5% caught and 28% right. But a third of its warnings repeated problems that were already official.
  On new warnings it reached only 7.3%.
- The first version overlooked new problems: it found 31% of artificial defects planted in the data. With 5 places for
  fast growth it finds 92%. On real recalls these 5 places prove right no more often than random warnings.
- Same component is not same failure. Of 50 caught recalls read one by one, 38% of the warnings described
  the failure that was recalled. This reading was done by an AI assistant and needs a human check.
- The expensive part, grouping by meaning, catches fewer recalls than the official component labels. It
  only makes the warnings easier to understand.

**Is it luck?** The lead over random warnings is clear, and version 1 beat them in every year from 2018 to 2026. The lead over the simple
method may be chance. Six more complex detectors and a new grouping every quarter did not catch more recalls.

**Language tools.** Every warning now has a summary made of counts and quotes, so nothing can be invented. A visitor can describe a problem in
their own words; the search finds the right group in 62% of the tests, plain words in 47%. A tool only stayed if it beat a simple method.
A small reader model did not at matching recalls to groups, so it is not used there. No large language model was needed.

**How sure is a warning?** Each warning now shows its chance and a range, for example 15% (8 to 22%). The stated chances match what happened
(1.4 points off on average), but they hardly separate warnings. The learned ranking beat the simple score clearly in 2022-2025 and lost in 2017-2020,
so I cannot claim it is always better.

**What I learned.** Most recalls start from data that only manufacturers have. Public complaints are a weak but
real signal. Comparing against simple and random methods was worth more than any extra model: without it, "28% of
warnings were right" would have sounded far better than it is.

Live dashboard: [recallradar.streamlit.app](https://recallradar.streamlit.app)
Code and all results: [github.com/dhakshithamohanrao/RecallRadar](https://github.com/dhakshithamohanrao/RecallRadar)

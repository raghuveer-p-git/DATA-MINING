Algorithm Name: Logistic regression 

1. Start.
2. Load the customer review dataset from the CSV file.
3. Identify the review text and sentiment label columns.
4. Remove rows with missing or empty review text and normalize the sentiment labels.
5. Use the review text as input and the sentiment label as the target. Exclude star ratings from the classifier input.
6. Replace selected positive and negative emoticons and emojis with text cues.
7. Remove HTML tags and URLs, then convert the review text to lowercase.
8. Expand supported contractions, such as “don’t” to “do not.”
9. Tokenize each review into words while retaining punctuation as clause boundaries.
10. Remove common stopwords while preserving negation cues such as “not,” “never,” and “without.”
11. Apply Porter stemming to reduce words to their stems.
12. When a negation cue occurs, prefix the next two eligible words with NOT_. Reset the negation scope at punctuation.
13. Create unigram and bigram features from the processed review text.
14. Split the labeled data into 80 percent training data and 20 percent test data using stratified sampling and random seed 42.
15. Fit the TF-IDF vectorizer on the training data using sublinear term frequency, a minimum document frequency of 2, and a maximum vocabulary size of 2,500 features.
16. Transform the training and test reviews using the fitted TF-IDF vectorizer.
17. Train a Multinomial Naive Bayes classifier on the training features and labels.
18. Train a Complement Naive Bayes classifier on the training features and labels.
19. Train a Logistic Regression classifier with L2 regularization on the training features and labels.
20. Train a Linear Support Vector Machine classifier on the training features and labels.
21. Use each trained classifier to predict the sentiment labels of the test reviews.
22. Calculate accuracy, macro F1 score, precision, recall, and the confusion matrix for each classifier.
23. If the training data has no more than 50,000 rows and each sentiment class has at least five examples, perform five-fold stratified cross-validation and calculate the mean macro F1 score.
24. Rank the classifiers by macro F1 score. If scores are tied, use accuracy to determine the higher-ranked classifier.
25. Optionally save the best classifier together with the fitted TF-IDF vectorizer and sentiment labels.
26. To classify a new review, repeat the same text preprocessing and transform it using the fitted TF-IDF vectorizer.
27. Pass the new review features to the selected classifier and return the predicted sentiment.
28. Stop.

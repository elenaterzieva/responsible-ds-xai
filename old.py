# y_current.to_numpy().reshape(-1, 1).flatten()
# # define min max scaler
# # scaler = MinMaxScaler()
# # scaler = MaxAbsScaler()
# scaler = StandardScaler()

# # transform data
# X_train_standard = scaler.fit_transform(X_current)

# X_test_standard = scaler.fit_transform(X_test)

# X_train_standard, X_test_standard

# mlp = MLPClassifier(solver='adam', hidden_layer_sizes=(
#     169, 169, 169), random_state=random_state, activation="logistic", learning_rate_init = 0.0005, max_iter=50)

# mlp.fit(X_train_standard, X_current)
# y_pred_mlp = mlp.predict(X_test_standard)
# recall_score(y_test, y_pred_mlp), mlp.score(X_test_standard, y_test)


# y_pred_af_b = model.predict(X_test, output_margin=False)
# acc, fnr, thresholds = acc_fnr_graph(y_test, y_pred_af_b)

# plt.plot(acc, fnr)
# plt.ylabel('Accuracy')
# plt.xlabel('False negative Rate')
# plt.show()
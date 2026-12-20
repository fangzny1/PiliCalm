abstract final class BuildConfig {
  static const int versionCode = int.fromEnvironment(
    'pili.code',
    defaultValue: 2,
  );
  static const String versionName = String.fromEnvironment(
    'pili.name',
    defaultValue: '1.0.0-calm.2',
  );

  static const int buildTime = int.fromEnvironment('pili.time');
  static const String commitHash = String.fromEnvironment(
    'pili.hash',
    defaultValue: 'N/A',
  );
  static const String buildDevice = String.fromEnvironment(
    'pili.device',
    defaultValue: 'N/A',
  );
}

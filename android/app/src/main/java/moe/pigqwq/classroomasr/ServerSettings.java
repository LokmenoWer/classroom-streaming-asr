package moe.pigqwq.classroomasr;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;

public final class ServerSettings {
    private static final String PREFERENCES = "server_settings";
    private static final String SERVER_URL = "server_url";
    private static final String ACCESS_TOKEN = "access_token";
    private static final String KEEP_TRANSCRIPTS = "keep_transcripts";

    private ServerSettings() {
    }

    private static SharedPreferences preferences(Context context) {
        return context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE);
    }

    public static String getServerUrl(Context context) {
        return preferences(context).getString(SERVER_URL, BuildConfig.SERVER_URL).trim();
    }

    public static String getAccessToken(Context context) {
        return preferences(context).getString(ACCESS_TOKEN, BuildConfig.ACCESS_TOKEN).trim();
    }

    public static void save(Context context, String serverUrl, String accessToken) {
        preferences(context).edit()
                .putString(SERVER_URL, serverUrl.trim())
                .putString(ACCESS_TOKEN, accessToken.trim())
                .apply();
    }

    static boolean keepText(Context context) {
        return preferences(context).getBoolean(KEEP_TRANSCRIPTS, true);
    }

    static void keepText(Context context, boolean enabled) {
        preferences(context).edit().putBoolean(KEEP_TRANSCRIPTS, enabled).apply();
    }

    public static boolean needsConfiguration(Context context) {
        String url = getServerUrl(context);
        String token = getAccessToken(context);
        String host = Uri.parse(url).getHost();
        return url.isEmpty() || token.isEmpty()
                || url.contains("YOUR_SERVER_IP")
                || token.startsWith("replace-")
                || host == null
                || host.equals("127.0.0.1")
                || host.equals("localhost")
                || host.equals("0.0.0.0");
    }
}

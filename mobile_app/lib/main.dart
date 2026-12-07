import 'package:flutter/material.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_database/firebase_database.dart';
import 'history_page.dart';


void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await Firebase.initializeApp();
  runApp(MyApp());
}

class MyApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Sound Detection Alerts',
      theme: ThemeData(
        brightness: Brightness.light,
        primaryColor: Colors.blueAccent,
        scaffoldBackgroundColor: Colors.blue[50],
        appBarTheme: AppBarTheme(
          backgroundColor: Colors.blueAccent,
          elevation: 4,
          centerTitle: true,
          titleTextStyle: TextStyle(
            fontSize: 22,
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
        textTheme: TextTheme(
          bodyMedium: TextStyle(
            fontSize: 18,
            color: Colors.black87,
          ),
        ),
      ),
      home: AlertPage(),
    );
  }
}

class AlertPage extends StatefulWidget {
  @override
  _AlertPageState createState() => _AlertPageState();
}

class _AlertPageState extends State<AlertPage> {
  final DatabaseReference _alertsRef = FirebaseDatabase.instance.ref('alerts');
  String _label = 'No sounds detected';
  String _message = 'All quiet. 💤';
  String _timestamp = '';

  @override
  void initState() {
    super.initState();
    _startListening();
  }

void _startListening() {
  _alertsRef.onChildAdded.listen((event) {
    final data = event.snapshot.value as Map?;
    if (data != null) {
      setState(() {
        _label = data['label'] ?? 'Unknown';
        _message = data['message'] ?? 'Sound detected!';
        _timestamp = data['timestamp'] ?? '';
      });

      // After 10 seconds, reset to "All quiet" mode
      Future.delayed(Duration(seconds: 10), () {
        setState(() {
          _label = 'No sounds detected';
          _message = 'All quiet. 💤';
          _timestamp = '';
        });
      });
    }
  });
}

  void _goToHistoryPage() {
    Navigator.push(
      context,
      MaterialPageRoute(builder: (context) => HistoryPage()),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('🔔 Sound Alerts'),
        actions: [
          IconButton(
            icon: Icon(Icons.history),
            onPressed: _goToHistoryPage,
            tooltip: 'View History',
          )
        ],
      ),
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(16.0),
          child: Card(
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(20),
            ),
            elevation: 8,
            color: Colors.white,
            child: Container(
              padding: EdgeInsets.all(24),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    Icons.notifications_active,
                    color: Colors.blueAccent,
                    size: 80,
                  ),
                  SizedBox(height: 20),
                  Text(
                    _label,
                    style: TextStyle(
                      fontSize: 26,
                      fontWeight: FontWeight.bold,
                      color: Colors.blueAccent,
                    ),
                    textAlign: TextAlign.center,
                  ),
                  SizedBox(height: 10),
                  Text(
                    _message,
                    style: TextStyle(
                      fontSize: 20,
                      color: Colors.black87,
                    ),
                    textAlign: TextAlign.center,
                  ),
                  SizedBox(height: 10),
                  if (_timestamp.isNotEmpty)
                    Text(
                      '🕒 $_timestamp',
                      style: TextStyle(
                        fontSize: 16,
                        color: Colors.grey[700],
                      ),
                      textAlign: TextAlign.center,
                    ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

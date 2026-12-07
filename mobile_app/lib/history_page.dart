import 'package:flutter/material.dart';
import 'package:firebase_database/firebase_database.dart';



class HistoryPage extends StatefulWidget {
  @override
  _HistoryPageState createState() => _HistoryPageState();
}

class _HistoryPageState extends State<HistoryPage> {
  final DatabaseReference _alertsRef = FirebaseDatabase.instance.ref('alerts');
  List<Map<String, dynamic>> _alertsHistory = [];

  @override
  void initState() {
    super.initState();
    _loadHistory();
  }

  void _loadHistory() {
    _alertsRef.onValue.listen((event) {
      final data = event.snapshot.value as Map?;
      if (data != null) {
        List<Map<String, dynamic>> loadedAlerts = [];
        data.forEach((key, value) {
          final alert = Map<String, dynamic>.from(value as Map);
          loadedAlerts.add(alert);
        });
        setState(() {
          _alertsHistory = loadedAlerts.reversed.toList(); // latest first
        });
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('📝 Alert History'),
      ),
      body: _alertsHistory.isEmpty
          ? Center(
              child: Text(
                'No alerts yet... 📭',
                style: TextStyle(fontSize: 18),
              ),
            )
          : ListView.builder(
              itemCount: _alertsHistory.length,
              itemBuilder: (context, index) {
                final alert = _alertsHistory[index];
                return Padding(
                  padding: const EdgeInsets.all(8.0),
                  child: Card(
                    elevation: 4,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(15),
                    ),
                    child: ListTile(
                      leading: Icon(
                        Icons.volume_up,
                        color: Colors.blueAccent,
                        size: 30,
                      ),
                      title: Text(
                        alert['label'] ?? 'Unknown',
                        style: TextStyle(
                          fontWeight: FontWeight.bold,
                          fontSize: 20,
                        ),
                      ),
                      subtitle: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(alert['message'] ?? ''),
                          SizedBox(height: 4),
                          Text(
                            '🕒 ${alert['timestamp'] ?? ''}',
                            style: TextStyle(color: Colors.grey[600]),
                          ),
                        ],
                      ),
                    ),
                  ),
                );
              },
            ),
    );
  }
}

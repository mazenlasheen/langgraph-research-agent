# Integrating ERP, MES and WMS

The three systems integrate by exchanging orders and confirmations. The ERP decides what should be produced, the MES manages how it is produced, and the WMS manages where the materials are.

## Typical data flow
The ERP releases a production order to the MES. The MES requests components from the WMS, which directs their picking and delivery to the line. When the work is done, the MES reports quantities and scrap to the ERP, and the WMS receives the finished goods into stock.

## ISA-95 levels
ISA-95 is an international standard for integrating enterprise and control systems. It places business planning such as ERP at level 4, manufacturing operations management such as MES at level 3, and monitoring and control of the physical process at the levels below.

## Common integration problems
Integration projects often struggle with mismatched master data, such as different item codes or units of measure in each system, and with unclear ownership of a record. A common remedy is to name one system of record for each type of data.
